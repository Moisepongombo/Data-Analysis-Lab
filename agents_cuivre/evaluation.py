"""Évaluation en temps réel des agents contre la régression logistique (mêmes dates), avec verdict prudent."""
from __future__ import annotations

import numpy as np
import pandas as pd

from vqc_cuivre.donnees import construire_jeu, variables
from vqc_cuivre.macro_bench import ajuster_lr
from vqc_cuivre.metriques import bootstrap_diff_ba, calibration, evaluer

from . import HORIZON
from .journal import lire, verifier

N_MIN = 60   # observations à cible connue avant tout verdict


def reference_lr(close: pd.Series, dates, horizon: int = HORIZON) -> pd.DataFrame:
    """Régression logistique refaite à chaque date avec les seules lignes dont la cible était connue à cette date."""
    jeu = construire_jeu(close, horizon)
    X, y = jeu.X, jeu.y
    F = variables(close)[X.columns]
    pos_close = {d: i for i, d in enumerate(close.index)}
    lignes = []
    for d in dates:
        d = pd.Timestamp(d)
        limite = close.index[pos_close[d] - horizon]
        tr = np.flatnonzero(X.index <= limite)
        mod = ajuster_lr(X, y, tr, horizon)
        lignes.append({"date": d, "p_lr": float(mod["predict"](F.loc[[d]])[0]), "seuil_lr": mod["seuil"],
                       "taux_base": float(y[tr].mean())})
    return pd.DataFrame(lignes).set_index("date")


def tableau(close: pd.Series, dossier, horizon: int = HORIZON) -> pd.DataFrame:
    verifier(dossier)
    e = pd.DataFrame(lire(dossier))
    if e.empty:
        return e
    e["date"] = pd.to_datetime(e["date_cloture"])
    pos = {d: i for i, d in enumerate(close.index)}
    cible = {}
    for d in e["date"]:
        i = pos.get(d)
        cible[d] = float(close.iloc[i + horizon] > close.iloc[i]) if i is not None and i + horizon < len(close) else np.nan
    e["y"] = e["date"].map(cible)
    return e


def evaluer_journal(close: pd.Series, dossier, horizon: int = HORIZON, n_min: int = N_MIN) -> dict:
    e = tableau(close, dossier, horizon)
    if e.empty:
        return {"n_total": 0, "n_ok": 0, "n_evaluables": 0, "verdict": "Journal vide."}
    ok = e[e.statut == "ok"]
    ev = ok.dropna(subset=["y"]).copy()
    res = {"n_total": int(len(e)), "n_ok": int(len(ok)), "n_echecs": int((e.statut != "ok").sum()),
           "n_en_attente": int(ok["y"].isna().sum()), "n_evaluables": int(len(ev)), "n_min": n_min,
           "premiere": str(e.date.min().date()), "derniere": str(e.date.max().date()),
           "simulation": bool(e.get("simulation", pd.Series([False])).any())}
    if len(ev) < 2:
        res["verdict"] = f"Provisoire : {len(ev)} prédiction(s) à cible connue sur {n_min} requises. Aucun score calculé."
        return res
    lr = reference_lr(close, ev.date, horizon)
    ev = ev.set_index("date").join(lr)
    y, pa, pb = ev["y"].to_numpy(), ev["proba_hausse"].astype(float).to_numpy(), ev["p_lr"].to_numpy()
    sb = float(ev["seuil_lr"].mean())
    a, b = evaluer(y, pa, 0.5), evaluer(y, pb, sb)
    base = float(ev["taux_base"].mean())
    brier_base = float(np.mean((y - base) ** 2))
    lo, hi = bootstrap_diff_ba(y, pa, 0.5, pb, sb) if len(ev) >= 10 else (float("nan"), float("nan"))
    res.update({"agents": a, "regression_logistique": b, "brier_taux_de_base": brier_base, "ecart_ba": a["balanced_accuracy"] - b["balanced_accuracy"],
                "ic95_ecart_ba": [lo, hi], "calibration_agents": calibration(y, pa, base)})
    if len(ev) < n_min:
        res["verdict"] = f"Provisoire : {len(ev)} prédictions à cible connue sur {n_min} requises. Ne rien conclure."
    elif res["ecart_ba"] > 0 and lo > 0 and a["brier"] < b["brier"]:
        res["verdict"] = "Les agents dépassent la régression logistique sur ces dates (BA et Brier, IC > 0). À reconfirmer sur une période suivante."
    else:
        res["verdict"] = "Les agents ne battent pas la régression logistique de façon établie : ne pas les utiliser comme signal."
    return res


def rapport(res: dict) -> str:
    L = ["# Agents LLM — évaluation en temps réel\n"]
    if res.get("simulation"):
        L.append("> ⚠️ **SIMULATION** : entrées produites par un faux modèle, aucune valeur prédictive.\n")
    L.append(f"- Prédictions enregistrées : {res['n_total']} (réussies {res['n_ok']}, échecs {res.get('n_echecs', 0)}, "
             f"en attente de cible {res.get('n_en_attente', 0)}) ; évaluables : **{res['n_evaluables']}** / {res.get('n_min', N_MIN)} requises.")
    if "agents" in res:
        a, b = res["agents"], res["regression_logistique"]
        L.append("\n| modèle | balanced accuracy | Brier | log loss | n |\n|---|---|---|---|---|")
        L.append(f"| Agents LLM (seuil 0,5 fixé d'avance) | {a['balanced_accuracy']:.3f} | {a['brier']:.3f} | {a['log_loss']:.3f} | {a['n']} |")
        L.append(f"| Régression logistique (refaite à chaque date) | {b['balanced_accuracy']:.3f} | {b['brier']:.3f} | {b['log_loss']:.3f} | {b['n']} |")
        L.append(f"| Taux de base | 0.500 | {res['brier_taux_de_base']:.3f} | | |")
        lo, hi = res["ic95_ecart_ba"]
        L.append(f"\nÉcart de BA (agents − régression) : {res['ecart_ba']:+.3f} (IC 95 % [{lo:+.3f} ; {hi:+.3f}]).")
        c = res["calibration_agents"]
        L.append(f"Calibration : {'vérifiée' if c['probabilite_calibree'] else 'non vérifiée → afficher un « score », pas une probabilité'}.")
    L.append(f"\n**Verdict : {res['verdict']}**")
    return "\n".join(L) + "\n"
