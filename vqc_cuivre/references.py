"""Références classiques, entraînées et évaluées selon les MÊMES règles que le VQC."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .metriques import choisir_seuil


class _Ref:
    nom = ""

    def __init__(self, k: int | None = None, graine: int = 0):
        self.k, self.graine, self.seuil = k, graine, 0.5

    def _cols(self, pre):
        return slice(None) if self.k is None else pre.selection(self.k)

    def ajuster(self, pre, Xtr, ytr, Xiv, yiv):
        c = self._cols(pre)
        self.cols = c
        self._fit(pre.standardiser(Xtr)[:, c], np.asarray(ytr).astype(int))
        self.seuil = choisir_seuil(yiv, self._proba(pre.standardiser(Xiv)[:, c]))
        return self

    def predict_proba(self, pre, X):
        return self._proba(pre.standardiser(X)[:, self.cols])


class Majoritaire(_Ref):
    nom = "classe_majoritaire"

    def _fit(self, X, y):
        self.taux = float(y.mean())
        self.classe = int(self.taux >= 0.5)

    def _proba(self, X):
        return np.full(len(X), self.taux)

    def ajuster(self, pre, Xtr, ytr, Xiv, yiv):
        self._fit(None, np.asarray(ytr).astype(int))
        self.seuil = 0.0 if self.classe else 1.0  # prédit toujours la classe majoritaire
        return self

    def predict_proba(self, pre, X):
        return np.full(len(X), self.taux)


class RegressionLogistique(_Ref):
    nom = "regression_logistique"

    def _fit(self, X, y):
        self.m = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500).fit(X, y)

    def _proba(self, X):
        return self.m.predict_proba(X)[:, 1]


class Arbres(_Ref):
    nom = "arbres_random_forest"

    def _fit(self, X, y):
        self.m = RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=20, class_weight="balanced",
                                        random_state=self.graine, n_jobs=1).fit(X, y)

    def _proba(self, X):
        return self.m.predict_proba(X)[:, 1]


def references(k_vqc: int):
    """Toutes les variables disponibles + une régression logistique restreinte aux k variables du VQC
    (isole l'apport du circuit à information égale)."""
    lr_k = RegressionLogistique(k=k_vqc)
    lr_k.nom = f"regression_logistique_{k_vqc}_variables"
    return [Majoritaire(), RegressionLogistique(), lr_k, Arbres()]


# ---------- « modèle actuel du projet » : Chronos-2 (optionnel, nécessite les poids) ----------
NIVEAUX = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def proba_hausse_depuis_quantiles(valeurs, dernier: float) -> float:
    """P(close[t+h] > close[t]) par interpolation de la fonction quantile de Chronos-2 (bornée à [0,05 ; 0,95])."""
    f = float(np.interp(dernier, np.asarray(valeurs, float), NIVEAUX, left=0.05, right=0.95))
    return float(np.clip(1.0 - f, 0.05, 0.95))


def _numpy(x):
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def probas_chronos(pipeline, close, dates, horizon: int, contexte: int = 128, lot: int = 32) -> np.ndarray:
    """Probabilités de hausse à `horizon` séances produites par le modèle actuel (contexte 128 séances,
    comme dans suivi.py)."""
    pos = {d: i for i, d in enumerate(close.index)}
    sorties = []
    dates = list(dates)
    for s in range(0, len(dates), lot):
        part = dates[s:s + lot]
        series = [close.iloc[max(0, pos[d] + 1 - contexte): pos[d] + 1].to_numpy("float32") for d in part]  # comme suivi.quantiles()
        q, _ = pipeline.predict_quantiles(series, prediction_length=horizon, quantile_levels=NIVEAUX)
        for d, qi in zip(part, q):
            sorties.append(proba_hausse_depuis_quantiles(_numpy(qi[0][-1]), float(close.iloc[pos[d]])))
    return np.array(sorties)
