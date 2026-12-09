from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, log_loss

EPS = 1e-6


def evaluer(y, p, seuil: float) -> dict:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y).astype(int)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, (p >= seuil).astype(int))),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "n": int(len(y)),
    }


def choisir_seuil(y_val, p_val) -> float:
    """Seuil maximisant la balanced accuracy sur la validation INTERNE uniquement.

    Départage les ex æquo vers 0,5 ; limité à [0,35 ; 0,65] pour éviter le sur-ajustement du seuil.
    """
    y = np.asarray(y_val).astype(int)
    if len(np.unique(y)) < 2:
        return 0.5
    meilleurs, score_max = [], -1.0
    for s in np.round(np.arange(0.35, 0.6501, 0.01), 2):
        sc = balanced_accuracy_score(y, (np.asarray(p_val) >= s).astype(int))
        if sc > score_max + 1e-12:
            meilleurs, score_max = [s], sc
        elif abs(sc - score_max) <= 1e-12:
            meilleurs.append(s)
    return float(min(meilleurs, key=lambda s: abs(s - 0.5)))


def ece(y, p, bins: int = 5) -> float:
    """Erreur de calibration attendue, par quantiles de score."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    ordre = np.argsort(p)
    parts = np.array_split(ordre, bins)
    return float(sum(len(i) / len(y) * abs(y[i].mean() - p[i].mean()) for i in parts if len(i)))


def calibration(y, p, taux_base: float) -> dict:
    """Le score n'est présenté comme une probabilité que si ces critères sont remplis (hors échantillon)."""
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    brier = float(brier_score_loss(y, p))
    brier_ref = float(brier_score_loss(y, np.full(len(y), taux_base)))
    e = ece(y, p)
    ok = bool(len(y) >= 300 and brier < brier_ref and e <= 0.05)
    return {"ece": e, "brier": brier, "brier_taux_de_base": brier_ref, "n": int(len(y)),
            "probabilite_calibree": ok,
            "regle": "n ≥ 300, Brier < Brier du taux de base, ECE ≤ 0,05 (hors échantillon)"}


def bootstrap_diff_ba(y, p_a, s_a, p_b, s_b, blocs: int = 5, n_boot: int = 1000, graine: int = 0):
    """IC 95 % de BA(a) − BA(b) par bootstrap par blocs (cibles à 5 séances autocorrélées)."""
    y = np.asarray(y).astype(int)
    pa, pb = (np.asarray(p_a) >= s_a).astype(int), (np.asarray(p_b) >= s_b).astype(int)
    rng = np.random.default_rng(graine)
    n = len(y)
    nb = int(np.ceil(n / blocs))
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, s + blocs) % n for s in rng.integers(0, n, nb)])[:n]
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(balanced_accuracy_score(y[idx], pa[idx]) - balanced_accuracy_score(y[idx], pb[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)
