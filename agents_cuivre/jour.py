"""Une journée : récupère prix + actualités, lance les agents, écrit l'entrée du journal."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import HORIZON
from .agents import VERSION_PROMPTS, executer
from .journal import ajouter, lire
from .sources import empreinte


def lancer_jour(close: pd.Series, llm, dossier: Path, items: list[dict], erreurs_sources: list[str] | None = None,
                macro: dict | None = None, maintenant: datetime | None = None, simulation: bool = False) -> dict:
    from vqc_cuivre.donnees import variables

    maintenant = (maintenant or datetime.now(timezone.utc)).astimezone(timezone.utc)
    dossier = Path(dossier)
    close = close.sort_index()
    date_cloture = str(close.index[-1].date())
    if any(e["id"] == date_cloture for e in lire(dossier)):
        raise FileExistsError(f"La prédiction pour la clôture du {date_cloture} est déjà enregistrée.")
    f = variables(close).iloc[-1].dropna().to_dict()
    base = {"version": 1, "id": date_cloture, "horodatage_utc": maintenant.isoformat(), "date_cloture": date_cloture,
            "close": float(close.iloc[-1]), "horizon": HORIZON, "modele_llm": getattr(llm, "modele", "?"),
            "prompts_sha": VERSION_PROMPTS, "entrees_sha": empreinte(items), "n_actualites": len(items),
            "erreurs_sources": erreurs_sources or [], "simulation": simulation}
    try:
        res = executer(llm, maintenant, close, f, items, macro)
        entree = {**base, "statut": "ok", "proba_hausse": res["decision"]["proba_hausse"], "confiance": res["decision"]["confiance"],
                  "raisons": res["decision"]["raisons"], "agents": res["resume_agents"], "erreur": None}
    except Exception as e:  # on consigne l'échec : la couverture est visible dans l'évaluation
        entree = {**base, "statut": "echec", "proba_hausse": None, "confiance": None, "raisons": [], "agents": {},
                  "erreur": f"{type(e).__name__}: {e}"}
    entree["jetons"] = dict(getattr(llm, "jetons", {}))
    (dossier / "entrees").mkdir(parents=True, exist_ok=True)           # titres exacts utilisés : audit possible
    (dossier / "entrees" / f"{date_cloture}.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    return ajouter(dossier, entree)
