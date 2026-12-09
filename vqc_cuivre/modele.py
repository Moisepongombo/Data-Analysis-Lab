"""Modèle complet sauvegardable : prétraitement + VQC + seuil + métadonnées."""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import HORIZON, __version__
from .donnees import construire_jeu, variables
from .pretraitement import Pretraitement
from .vqc import VQC


class ModeleCuivre:
    def __init__(self, pre: Pretraitement, vqc: VQC, seuil: float, meta: dict):
        self.pre, self.vqc, self.seuil, self.meta = pre, vqc, float(seuil), meta

    @property
    def version(self) -> str:
        return self.meta["version"]

    def scores(self, X: pd.DataFrame) -> np.ndarray:
        return self.vqc.predict_proba(self.pre.angles(X, self.vqc.config.n_qubits))

    def predire(self, close: pd.Series, maintenant: pd.Timestamp | None = None, exog: pd.DataFrame | None = None) -> dict:
        """Prédiction pour la dernière clôture disponible (aucune information postérieure n'est utilisée)."""
        close = close.sort_index()
        if self.meta.get("variables_macro"):
            if exog is None:  # modèle entraîné avec des variables macro : on les recrée (réseau requis)
                from .macro import exogenes_automatiques

                exog = exogenes_automatiques(close, self.meta["macro_config"])
            f = variables(close, exog)[list(self.pre.noms)].iloc[-1:]
        else:
            f = variables(close)[list(self.pre.noms)].iloc[-1:]
        if f.isna().any(axis=None):
            raise ValueError("Historique insuffisant pour calculer les variables.")
        score = float(self.scores(f)[0])
        date = close.index[-1]
        maintenant = maintenant or pd.Timestamp.now()
        return {
            "date_dernieres_donnees": str(pd.Timestamp(date).date()),
            "horizon_seances": self.meta.get("horizon", HORIZON),
            "score_vqc": score,
            "signal_hausse": bool(score >= self.seuil),
            "seuil": self.seuil,
            "score_est_probabilite": bool(self.meta["calibration"]["probabilite_calibree"]),
            "version_modele": self.version,
            "statut": "expérimental",
            "donnees_obsoletes": bool((maintenant.normalize() - pd.Timestamp(date).normalize()).days > 4),
        }

    def sauvegarder(self, dossier: Path) -> Path:
        dossier = Path(dossier)
        self.vqc.sauvegarder(dossier)
        (dossier / "modele.json").write_text(json.dumps({
            "meta": self.meta, "seuil": self.seuil, "pretraitement": self.pre.vers_dict(),
        }, indent=2, ensure_ascii=False))
        return dossier

    @classmethod
    def charger(cls, dossier: Path) -> "ModeleCuivre":
        d = json.loads((Path(dossier) / "modele.json").read_text())
        return cls(Pretraitement.depuis_dict(d["pretraitement"]), VQC.charger(dossier), d["seuil"], d["meta"])


def nouvelle_version(config: dict, data_fin: str, graine: int) -> str:
    h = hashlib.sha256(json.dumps([config, data_fin, graine, __version__], sort_keys=True).encode()).hexdigest()[:8]
    return f"vqc-{data_fin.replace('-', '')}-{h}"


def meta_base(version: str, jeu, config, seuil, metriques: dict, calibration: dict, graine: int, features: list[str]) -> dict:
    import pennylane

    return {
        "version": version, "horizon": jeu.horizon, "cible": "close[t+5] > close[t]",
        "donnees_synthetiques": jeu.synthetique, "premiere_date": str(jeu.close.index[0].date()),
        "derniere_date": str(jeu.close.index[-1].date()), "config": config.vers_dict(), "graine": graine,
        "variables_retenues": features, "variables_macro": list(getattr(jeu, "exog_cols", ())),
        "macro_config": getattr(jeu, "macro_config", None), "metriques_validation_finale": metriques, "calibration": calibration,
        "cree_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"pennylane": pennylane.__version__, "numpy": np.__version__, "python": platform.python_version()},
    }
