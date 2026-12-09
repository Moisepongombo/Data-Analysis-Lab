"""Benchmark macro A/B/C avec une régression logistique : quelles données macro améliorent le modèle sur des dates futures ?

A = variables déjà utilisées dans `hg_essai` (clôtures du cuivre seules)
B = A + dollar américain + taux américains (marchés, aucune révision)
C = B + séries mensuelles dont la disponibilité HISTORIQUE est vérifiable (valeurs « vintage » ALFRED, ou CSV fourni
    avec une date de publication par ligne). Les autres séries sont ÉCARTÉES et la raison est écrite dans le rapport.

Règles : mêmes dates et mêmes fenêtres pour toutes les versions ; prétraitement, sélection de variables, régularisation et
seuil ajustés sur l'entraînement/validation interne seulement ; cibles purgées ; période ultérieure jamais utilisée évaluée
UNE seule fois (verrou) si elle existe, sinon les gains sont PROVISOIRES.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from . import HORIZON
from .donnees import construire_jeu, variables
from .metriques import bootstrap_diff_ba, choisir_seuil, evaluer
from .pretraitement import Pretraitement
from .validation import plan_walk_forward, separer_interne

TICKERS = {"dollar": "DX-Y.NYB", "taux10": "^TNX", "taux3m": "^IRX"}
GRILLE_C = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
SEUIL_FENETRES = 0.75       # part minimale de fenêtres où le gain doit apparaître (5 sur 6)
SEUIL_GAIN_BA = 0.005       # gain moyen minimal de balanced accuracy

# Séries examinées pour C : ce qui est retenu, ce qui est écarté et pourquoi.
CATALOGUE = [
    {"variable": "dollar (DX-Y.NYB)", "source": "ICE via Yahoo Finance", "frequence": "quotidienne",
     "disponibilite": "clôture de séance, jamais révisée ; utilisée avec 1 séance de décalage (clôtures à des heures différentes)",
     "groupe": "B", "statut": "retenue"},
    {"variable": "taux 10 ans (^TNX), 3 mois (^IRX), pente", "source": "CBOE via Yahoo Finance", "frequence": "quotidienne",
     "disponibilite": "clôture de séance, jamais révisée ; 1 séance de décalage", "groupe": "B", "statut": "retenue"},
    {"variable": "production industrielle américaine (INDPRO)", "source": "Réserve fédérale G.17 via ALFRED (API FRED)",
     "frequence": "mensuelle",
     "disponibilite": "valeurs en vigueur à chaque date (vintages ALFRED, `realtime_start`) ; publiée vers le 15-17 du mois suivant ; "
                      "1 séance de décalage", "groupe": "C", "statut": "retenue SI clé API FRED fournie (--fred-cle), sinon écartée"},
    {"variable": "PMI manufacturier chinois (NBS / Caixin-S&P Global)", "source": "—", "frequence": "mensuelle",
     "disponibilite": "aucune source gratuite accessible avec l'historique des dates de publication (Caixin/S&P Global est "
                      "propriétaire ; FRED ne porte pas le PMI officiel)", "groupe": "C",
     "statut": "écartée, sauf CSV fourni (--externe) avec date_publication"},
    {"variable": "stocks de cuivre (LME / COMEX / SHFE)", "source": "—", "frequence": "quotidienne",
     "disponibilite": "pas d'archive gratuite des valeurs telles que publiées (LME payant ; rapports CME sans historique exploitable)",
     "groupe": "C", "statut": "écartée, sauf CSV fourni (--externe) avec date_publication"},
    {"variable": "activité industrielle chinoise (production industrielle)", "source": "NBS / OCDE via FRED", "frequence": "mensuelle",
     "disponibilite": "séries FRED OCDE révisées, délai de publication non établi de façon vérifiable", "groupe": "C",
     "statut": "écartée"},
]


# ---------------------------------------------------------------- sources (réseau requis)
def telecharger_dollar_taux(periode: str = "15y") -> pd.DataFrame:
    import yfinance as yf

    cols = {}
    for nom, tick in TICKERS.items():
        s = yf.Ticker(tick).history(period=periode, auto_adjust=False)["Close"].dropna()
        s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
        cols[nom] = s[~s.index.duplicated(keep="last")]
    return pd.DataFrame(cols).sort_index()


def alfred_vintages(code: str, cle: str, debut: str = "2009-01-01") -> pd.DataFrame:
    """Toutes les valeurs de `code` avec la date à laquelle chacune est devenue disponible (`realtime_start`)."""
    from urllib.request import urlopen

    lignes, offset = [], 0
    while True:
        url = (f"https://api.stlouisfed.org/fred/series/observations?series_id={code}&api_key={cle}&file_type=json"
               f"&realtime_start={debut}&realtime_end=9999-12-31&observation_start=2007-01-01&limit=100000&offset={offset}")
        d = json.load(urlopen(url, timeout=90))
        lignes += d["observations"]
        offset += len(d["observations"])
        if not d["observations"] or offset >= int(d["count"]):
            break
    df = pd.DataFrame(lignes)
    df["valeur"] = pd.to_numeric(df["value"], errors="coerce")
    return df.rename(columns={"date": "date"})[["date", "realtime_start", "valeur"]]


def externe_csv(chemin: Path) -> pd.DataFrame:
    """CSV fourni par l'utilisateur : date_observation, date_publication, valeur (une ligne par publication/révision)."""
    df = pd.read_csv(chemin)
    manque = {"date_observation", "date_publication", "valeur"} - set(df.columns)
    if manque:
        raise ValueError(f"{chemin} : colonnes manquantes {sorted(manque)}")
    df["date_observation"], df["date_publication"] = pd.to_datetime(df.date_observation), pd.to_datetime(df.date_publication)
    if (df.date_publication < df.date_observation).any():
        raise ValueError(f"{chemin} : une date de publication précède sa date d'observation.")
    return df.rename(columns={"date_observation": "date", "date_publication": "realtime_start"})[["date", "realtime_start", "valeur"]]


# ---------------------------------------------------------------- variables (sans fuite)
def variables_dollar_taux(index: pd.DatetimeIndex, m: pd.DataFrame) -> pd.DataFrame:
    # dernier cours connu reporté sur les jours manquants (jusqu'à 15 jours) : n'utilise que le passé
    # 1) comblement colonne par colonne (jours fériés : le dollar cote, pas les taux) ; 2) alignement sur les dates du cuivre
    m = m.sort_index().ffill(limit=10).reindex(index, method="ffill", tolerance=pd.Timedelta(days=15))
    ld = np.log(m["dollar"].where(m["dollar"] > 0))
    f = pd.DataFrame(index=index)
    f["dollar_mom5"], f["dollar_mom20"] = ld - ld.shift(5), ld - ld.shift(20)
    f["taux10_chg5"], f["taux10_chg20"] = m["taux10"].diff(5), m["taux10"].diff(20)
    f["taux3m_chg20"], f["pente_10a_3m"] = m["taux3m"].diff(20), m["taux10"] - m["taux3m"]
    return f.shift(1).replace([np.inf, -np.inf], np.nan)          # information connue à t-1 seulement


def variables_vintage(index: pd.DatetimeIndex, vint: pd.DataFrame, prefixe: str, mode: str = "log") -> pd.DataFrame:
    """Variables d'une série mensuelle calculées avec les valeurs EN VIGUEUR à chaque date (vintages).

    `vint` : colonnes date (observation), realtime_start (date de disponibilité), valeur.
    mode « log » : variation sur 12 mois et sur 3 mois en logarithme ; mode « niveau » : dernier niveau et variation sur 3 mois.
    Au jour t, on n'utilise que les vintages publiés avant t (1 séance de décalage supplémentaire par prudence).
    """
    v = vint.dropna(subset=["valeur"]).copy()
    v["date"], v["realtime_start"] = pd.to_datetime(v["date"]), pd.to_datetime(v["realtime_start"])
    v = v.sort_values(["date", "realtime_start"]).drop_duplicates(["date", "realtime_start"], keep="last")
    mat = v.pivot(index="date", columns="realtime_start", values="valeur").sort_index().sort_index(axis=1).ffill(axis=1)
    sortie = {}
    for r in mat.columns:
        x = mat[r].dropna().to_numpy()
        if len(x) < 14:
            continue
        sortie[r] = (math.log(x[-1]) - math.log(x[-13]), math.log(x[-1]) - math.log(x[-4])) if mode == "log" \
            else (x[-1], x[-1] - x[-4])
    noms = (f"{prefixe}_yoy", f"{prefixe}_chg3") if mode == "log" else (f"{prefixe}_niveau", f"{prefixe}_chg3")
    res = pd.DataFrame.from_dict(sortie, orient="index", columns=noms).sort_index()
    res = res[~res.index.duplicated(keep="last")]
    return res.reindex(index.union(res.index)).ffill().reindex(index).shift(1)


def construire_extras(close, dollar_taux, indpro_vint, externes: dict[str, pd.DataFrame]):
    """Retourne (extras, groupes) ; groupes = {nom: [colonnes]} dans l'ordre B puis C."""
    parts, groupes = [], {}
    dollar_taux = dollar_taux.sort_index().ffill(limit=10)
    f = variables_dollar_taux(close.index, dollar_taux)
    parts.append(f)
    groupes["dollar"] = [c for c in f.columns if c.startswith("dollar")]
    groupes["taux"] = [c for c in f.columns if not c.startswith("dollar")]
    if indpro_vint is not None:
        f = variables_vintage(close.index, indpro_vint, "indpro", "log")
        parts.append(f), groupes.update({"indpro": list(f.columns)})
    for nom, vint in (externes or {}).items():
        f = variables_vintage(close.index, vint, nom, "niveau")
        parts.append(f), groupes.update({nom: list(f.columns)})
    # placebos : même dollar, décalé circulairement d'un tiers / deux tiers de la série (même autocorrélation, aucun lien réel)
    for i, frac in enumerate((1 / 3, 2 / 3), 1):
        off = max(int(len(dollar_taux) * frac), 1)
        d2 = dollar_taux.copy()
        dl = dollar_taux["dollar"].dropna()
        d2["dollar"] = pd.Series(np.roll(dl.to_numpy(), off), index=dl.index).reindex(d2.index).ffill(limit=10)
        f = variables_dollar_taux(close.index, d2)[groupes["dollar"]].add_prefix(f"placebo{i}_")
        parts.append(f)
        groupes[f"placebo{i}"] = list(f.columns)
    return pd.concat(parts, axis=1), groupes


def definir_versions(base_cols: list[str], groupes: dict[str, list[str]]):
    """A, B, C (principales) + variantes de diagnostic « un groupe à la fois »."""
    B_groupes = ["dollar", "taux"]
    placebos = [g for g in groupes if g.startswith("placebo")]
    C_groupes = [g for g in groupes if g not in B_groupes and g not in placebos]
    cols = lambda gs: [c for g in gs for c in groupes[g]]
    v = {"A": base_cols, "B": base_cols + cols(B_groupes), "C": base_cols + cols(B_groupes + C_groupes)}
    diag = {"A+dollar": base_cols + cols(["dollar"]), "A+taux": base_cols + cols(["taux"])}
    for g in placebos:
        diag[f"A+{g}"] = base_cols + cols([g])
    for g in C_groupes:
        diag[f"B+{g}"] = v["B"] + cols([g])
    return v, diag


# ---------------------------------------------------------------- modèle : régression logistique, tout ajusté sur l'entraînement
def _poids(y):
    y = np.asarray(y).astype(int)
    n1 = max(y.sum(), 1); n0 = max(len(y) - y.sum(), 1)
    return np.where(y == 1, len(y) / (2 * n1), len(y) / (2 * n0))


def ajuster_lr(X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, horizon: int) -> dict:
    """Choisit k (nombre de variables) et C (régularisation) sur une validation interne purgée de la fin de `tr`,
    choisit le seuil sur cette même validation interne, puis réajuste sur tout `tr`."""
    a, b = separer_interne(tr, horizon)
    nc = X.shape[1]
    ks = sorted({min(k, nc) for k in (4, 8, 12, nc)})
    pre_i = Pretraitement().fit(X.iloc[a], y[a])
    Za, Zb = pre_i.standardiser(X.iloc[a]), pre_i.standardiser(X.iloc[b])
    meilleur = None
    for k in ks:                                        # ordre croissant : à égalité, le plus simple gagne
        cols = pre_i.selection(k)
        for C in GRILLE_C:                              # du plus régularisé au moins régularisé
            m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Za[:, cols], y[a])
            p = np.clip(m.predict_proba(Zb[:, cols])[:, 1], 1e-6, 1 - 1e-6)
            ll = log_loss(y[b], p, labels=[0, 1], sample_weight=_poids(y[b]))
            if meilleur is None or ll < meilleur[0] - 1e-9:
                meilleur = (ll, k, C, p)
    _, k, C, p_b = meilleur
    seuil = choisir_seuil(y[b], p_b)
    pre = Pretraitement().fit(X.iloc[tr], y[tr])
    cols = pre.selection(k)
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(pre.standardiser(X.iloc[tr])[:, cols], y[tr])
    return {"predict": lambda Xr: m.predict_proba(pre.standardiser(Xr)[:, cols])[:, 1], "seuil": seuil, "k": k, "C": C,
            "variables": pre.noms_selection(k)}


# ---------------------------------------------------------------- évaluation
def _evaluer_fenetres(X, y, plan, versions: dict[str, list[str]]):
    lignes, pooled = [], {}
    for pli in plan.plis:
        for nom, cols in versions.items():
            Xv = X[cols]
            mod = ajuster_lr(Xv, y, pli.train, plan.horizon)
            p = mod["predict"](Xv.iloc[pli.val])
            r = evaluer(y[pli.val], p, mod["seuil"])
            lignes.append({"version": nom, "pli": pli.nom, **r, "seuil": mod["seuil"], "k": mod["k"], "C": mod["C"],
                           "n_train": int(len(pli.train)), "debut_val": str(X.index[pli.val[0]].date()),
                           "fin_val": str(X.index[pli.val[-1]].date()), "variables": "|".join(mod["variables"])})
            pooled.setdefault(nom, []).append((pli.val, p - mod["seuil"] + 0.5))   # seuil ramené à 0,5 pour le bootstrap
    return pd.DataFrame(lignes), pooled


def _comparer(res: pd.DataFrame, pooled, y, cand: str, ref: str) -> dict:
    a, b = res[res.version == cand].set_index("pli"), res[res.version == ref].set_index("pli")
    d_ba, d_br = a.balanced_accuracy - b.balanced_accuracy, a.brier - b.brier
    idx = np.concatenate([v for v, _ in pooled[cand]])
    pa, pb = np.concatenate([p for _, p in pooled[cand]]), np.concatenate([p for _, p in pooled[ref]])
    lo, hi = bootstrap_diff_ba(y[idx], pa, 0.5, pb, 0.5)
    n = len(d_ba)
    ok = bool((d_ba > 0).sum() >= math.ceil(SEUIL_FENETRES * n) and d_ba.mean() >= SEUIL_GAIN_BA and d_br.mean() <= 0 and lo > 0)
    return {"candidat": cand, "reference": ref, "fenetres_en_gain": int((d_ba > 0).sum()), "n_fenetres": n,
            "delta_ba_moyen": float(d_ba.mean()), "delta_brier_moyen": float(d_br.mean()),
            "ic95_delta_ba_poole": [lo, hi], "gain_repete": ok}


def decider(comp: dict) -> str:
    sat_b, sat_c = comp["B_vs_A"]["gain_repete"], comp["C_vs_A"]["gain_repete"]
    if not (sat_b or sat_c):
        return "A"
    if sat_b and sat_c:
        return "C" if comp["C_vs_B"]["gain_repete"] else "B"
    return "B" if sat_b else "C"


def lancer_macro(close: pd.Series, dollar_taux: pd.DataFrame, sortie: Path, indpro_vint=None, externes=None,
                 gel_jusqu_au: str | None = None, n_plis: int = 6, jours_validation: int = 126, train_min: int = 500,
                 confirmation_min: int = 60, jours_consultes: int = 252, commande: str = "", synthetique: bool = False,
                 horizon: int = HORIZON, test_final: int = 0) -> dict:
    t0 = time.perf_counter()
    sortie = Path(sortie)
    if (sortie / "confirmation.lock").exists():
        raise RuntimeError(f"La période de confirmation de {sortie} a déjà été utilisée : choisissez un autre --sortie.")
    sortie.mkdir(parents=True, exist_ok=True)
    h = horizon
    close = close.sort_index()
    extras, groupes = construire_extras(close, dollar_taux, indpro_vint, externes or {})
    jeu = construire_jeu(close, h, extras)
    X, y = jeu.X, jeu.y
    base_cols = [c for c in X.columns if c not in extras.columns]
    versions, diag = definir_versions(base_cols, groupes)
    n = len(X)

    # --- période ultérieure jamais utilisée : lignes dont la cible n'était pas connue lors de `hg_essai`
    n_conf, debut_conf = 0, None
    consultees = set()
    if gel_jusqu_au:
        gel = pd.Timestamp(gel_jusqu_au)
        pos_gel = int(close.index.searchsorted(gel, side="right")) - 1
        derniere_etiquetee = close.index[max(pos_gel - h, 0)]            # dernière ligne étiquetée de hg_essai
        apres = X.index > derniere_etiquetee
        n_conf = int(apres.sum())
        avant = X.index[X.index <= derniere_etiquetee]
        consultees = set(avant[-jours_consultes:])                       # fenêtre de test déjà consultée
        if n_conf >= confirmation_min:
            debut_conf = str(X.index[apres][0].date())
        else:
            n_conf_utilisable = 0
    conf_utilisable = n_conf if (gel_jusqu_au and n_conf >= confirmation_min) else 0
    type_conf = "période ultérieure à hg_essai"
    if not gel_jusqu_au and test_final:      # horizon jamais consulté : on réserve la fin de l'historique, vue une seule fois
        conf_utilisable, n_conf, type_conf = int(test_final), int(test_final), f"derniers {test_final} jours réservés (jamais consultés à l'horizon {h})"
    plan = plan_walk_forward(n, h, conf_utilisable, jours_validation, n_plis, train_min)

    res, pooled = _evaluer_fenetres(X, y, plan, {**versions, **diag})
    consultee_par_pli = {p.nom: bool(any(X.index[i] in consultees for i in p.val)) for p in plan.plis}
    res["consultee_hg_essai"] = res.pli.map(consultee_par_pli)
    comp = {"B_vs_A": _comparer(res, pooled, y, "B", "A"), "C_vs_A": _comparer(res, pooled, y, "C", "A"),
            "C_vs_B": _comparer(res, pooled, y, "C", "B")}
    c_identique_b = versions["C"] == versions["B"]
    choix = "A" if c_identique_b and not comp["B_vs_A"]["gain_repete"] else decider(comp)
    if c_identique_b and choix == "C":
        choix = "B"
    diagnostics = {g: _comparer(res, pooled, y, g, ref) for g, ref in
                   [("A+dollar", "A"), ("A+taux", "A")] + [(k, "A") for k in diag if k.startswith("A+placebo")]
                   + [(k, "B") for k in diag if k.startswith("B+")]}

    # --- confirmation, une seule fois, sur la période ultérieure
    confirmation = {"type": type_conf, "statut": "non disponible", "n_lignes_apres_hg_essai": n_conf, "minimum_requis": confirmation_min}
    if conf_utilisable:
        for nom in ("A", choix) if choix != "A" else ("A",):
            mod = ajuster_lr(X[versions[nom]], y, plan.dev, h)
            p = mod["predict"](X[versions[nom]].iloc[plan.test])
            confirmation.setdefault("scores", {})[nom] = evaluer(y[plan.test], p, mod["seuil"])
        s = confirmation["scores"]
        confirmation.update({"statut": "évaluée une fois", "debut": str(X.index[plan.test[0]].date()),
                             "fin": str(X.index[plan.test[-1]].date()), "n": int(len(plan.test))})
        if choix != "A":
            confirmation["delta_ba"] = s[choix]["balanced_accuracy"] - s["A"]["balanced_accuracy"]
            confirmation["delta_brier"] = s[choix]["brier"] - s["A"]["brier"]
            confirmation["confirme"] = bool(confirmation["delta_ba"] > 0 and confirmation["delta_brier"] <= 0)
        (sortie / "confirmation.lock").write_text(f"Évaluée le {pd.Timestamp.now().isoformat()}\n")

    resume = {
        "synthetique": synthetique, "horizon": h, "cible": f"close[t+{h}] > close[t]", "n_lignes": n,
        "premiere_date": str(X.index[0].date()), "derniere_date": str(X.index[-1].date()),
        "derniere_cloture": str(close.index[-1].date()), "gel_jusqu_au": gel_jusqu_au,
        "versions": {k: {"colonnes": v, "n_variables": len(v)} for k, v in {**versions, **diag}.items()},
        "c_identique_a_b": c_identique_b, "groupes": groupes, "catalogue": CATALOGUE,
        "extras_utilises": {"indpro": indpro_vint is not None, "externes": sorted(externes or {})},
        "fenetres": [{"nom": p.nom, "debut_val": str(X.index[p.val[0]].date()), "fin_val": str(X.index[p.val[-1]].date()),
                      "n_val": int(len(p.val)), "n_train": int(len(p.train)), "consultee_hg_essai": consultee_par_pli[p.nom]}
                     for p in plan.plis],
        "comparaisons": comp, "diagnostics": diagnostics, "version_retenue": choix,
        "confirmation": confirmation, "provisoire": confirmation["statut"] != "évaluée une fois",
        "regle": {"fenetres_minimales": f"{SEUIL_FENETRES:.2f} des fenêtres", "gain_ba_moyen_min": SEUIL_GAIN_BA,
                  "brier": "ne doit pas se dégrader en moyenne", "ic": "borne basse de l'IC 95 % (bootstrap par blocs) > 0"},
        "commande": commande, "duree_s": time.perf_counter() - t0,
    }
    res.to_csv(sortie / "macro_par_fenetre.csv", index=False)
    (sortie / "macro_resultats.json").write_text(json.dumps(resume, indent=2, ensure_ascii=False, default=float))
    (sortie / "macro_rapport.md").write_text(tableau_macro(sortie), encoding="utf-8")
    return resume


# ---------------------------------------------------------------- affichage (utilisé par `tableau`)
def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def tableau_macro(dossier: Path) -> str:
    dossier = Path(dossier)
    r = json.loads((dossier / "macro_resultats.json").read_text())
    d = pd.read_csv(dossier / "macro_par_fenetre.csv")
    L = []
    if r["synthetique"]:
        L.append("> ⚠️ **DONNÉES SYNTHÉTIQUES** : ce rapport vérifie la chaîne de calcul, il ne dit rien sur le cuivre.\n")
    L.append(f"# Benchmark macro A/B/C — régression logistique, cible `close[t+{r['horizon']}] > close[t]`\n")
    L.append(f"- Échantillon commun aux trois versions : **{r['n_lignes']} observations**, du {r['premiere_date']} au {r['derniere_date']} "
             f"(dernière clôture disponible : {r['derniere_cloture']}).")
    for k in ("A", "B", "C"):
        v = r["versions"][k]
        L.append(f"- **{k}** : {v['n_variables']} variables" + (" (identique à B : aucune série de C vérifiable)" if k == "C" and r["c_identique_a_b"] else ""))

    L.append("\n## 1. Variables ajoutées : source, fréquence, disponibilité historique\n")
    cat = pd.DataFrame(r["catalogue"])[["variable", "source", "frequence", "disponibilite", "statut"]]
    L.append(_md(cat))
    L.append(f"\nSéries effectivement utilisées dans C : INDPRO = {'oui' if r['extras_utilises']['indpro'] else 'non'} ; "
             f"CSV externes = {', '.join(r['extras_utilises']['externes']) or 'aucun'}.")

    L.append("\n## 2. Fenêtres de validation (mêmes dates pour A, B, C ; entraînement extensible, cibles purgées)\n")
    f = pd.DataFrame(r["fenetres"])
    f["consultée dans hg_essai"] = f.pop("consultee_hg_essai").map({True: "oui", False: "non"})
    L.append(_md(f.rename(columns={"debut_val": "début", "fin_val": "fin", "n_val": "n validation", "n_train": "n entraînement"})))

    L.append("\n## 3. Balanced accuracy et Brier par fenêtre, écart par rapport à A\n")
    lignes = []
    for pli in sorted(d.pli.unique()):
        a = d[(d.version == "A") & (d.pli == pli)].iloc[0]
        for k in ("A", "B", "C"):
            x = d[(d.version == k) & (d.pli == pli)].iloc[0]
            lignes.append({"fenêtre": pli, "version": k, "n": int(x.n), "BA": x.balanced_accuracy, "Brier": x.brier,
                           "Δ BA vs A": x.balanced_accuracy - a.balanced_accuracy, "Δ Brier vs A": x.brier - a.brier})
    L.append(_md(pd.DataFrame(lignes)))
    moy = d[d.version.isin(["A", "B", "C"])].groupby("version")[["balanced_accuracy", "brier"]].mean().reset_index()
    L.append("\nMoyennes sur les fenêtres :\n")
    L.append(_md(moy.rename(columns={"version": "version", "balanced_accuracy": "BA moyenne", "brier": "Brier moyen"})))

    L.append("\n## 4. Le gain revient-il sur plusieurs fenêtres ?\n")
    rows = []
    for nom, c in r["comparaisons"].items():
        rows.append({"comparaison": nom.replace("_vs_", " vs "), "fenêtres en gain": f"{c['fenetres_en_gain']}/{c['n_fenetres']}",
                     "Δ BA moyen": c["delta_ba_moyen"], "Δ Brier moyen": c["delta_brier_moyen"],
                     "IC 95 % Δ BA (poolé)": f"[{c['ic95_delta_ba_poole'][0]:+.3f} ; {c['ic95_delta_ba_poole'][1]:+.3f}]",
                     "gain répété": "oui" if c["gain_repete"] else "non"})
    L.append(_md(pd.DataFrame(rows)))
    L.append(f"\nRègle (toutes les conditions) : gain de BA dans ≥ {r['regle']['fenetres_minimales']}, gain moyen ≥ "
             f"{r['regle']['gain_ba_moyen_min']}, Brier non dégradé en moyenne, {r['regle']['ic']}.")

    L.append("\n## 5. Quelle donnée apporte quoi ? (un groupe à la fois)\n")
    rows = [{"ajout": k, "référence": c["reference"], "fenêtres en gain": f"{c['fenetres_en_gain']}/{c['n_fenetres']}",
             "Δ BA moyen": c["delta_ba_moyen"], "Δ Brier moyen": c["delta_brier_moyen"],
             "gain répété": "oui" if c["gain_repete"] else "non"} for k, c in r["diagnostics"].items()]
    L.append(_md(pd.DataFrame(rows)))
    L.append("\nLes lignes « placebo » ajoutent le dollar décalé circulairement d'un tiers / deux tiers de la série (aucun lien réel avec le cuivre) : "
             "elles mesurent le risque de faux positif de la règle.")
    if any(c["gain_repete"] for k, c in r["diagnostics"].items() if "placebo" in k):
        L.append("\n> ⚠️ **Un placebo satisfait aussi la règle de gain répété** : la règle n'est pas assez discriminante sur ces données. "
                 "Ne conclure à l'utilité d'une donnée que si son gain dépasse nettement celui des placebos.")

    L.append("\n## 6. Variables retenues (sélection ajustée sur chaque entraînement)\n")
    rows = []
    for k in ("A", "B", "C"):
        dk = d[d.version == k]
        freq = pd.Series([v for s in dk.variables for v in s.split("|") if v]).value_counts()
        rows.append({"version": k, "k moyen": float(dk.k.mean()), "C médian": float(dk.C.median()),
                     "variables les plus souvent retenues": ", ".join(f"{n} ({c}/{len(dk)})" for n, c in freq.head(6).items())})
    L.append(_md(pd.DataFrame(rows)))
    derniere = d[d.pli == d.pli.max()].set_index("version")
    L.append("\nDernière fenêtre — " + " ; ".join(f"{k} : {derniere.loc[k, 'variables'].replace('|', ', ')}" for k in ("A", "B", "C")))

    L.append("\n## 7. Confirmation sur une période jamais utilisée\n")
    c = r["confirmation"]
    if c["statut"] == "évaluée une fois":
        s = c["scores"]
        L.append(f"Période ({c.get('type', 'ultérieure')}) : {c['debut']} → {c['fin']} ({c['n']} observations), évaluée une seule fois.\n")
        L.append(_md(pd.DataFrame([{"version": k, "BA": v["balanced_accuracy"], "Brier": v["brier"], "n": v["n"]} for k, v in s.items()])))
        if "confirme" in c:
            L.append(f"\nÉcart vs A : ΔBA {c['delta_ba']:+.3f}, ΔBrier {c['delta_brier']:+.4f} → "
                     f"{'**confirmé**' if c['confirme'] else '**non confirmé**'}.")
    else:
        L.append(f"Aucune période ultérieure exploitable : {c['n_lignes_apres_hg_essai']} observation(s) à cible connue après la "
                 f"dernière ligne étiquetée de `hg_essai` (minimum {c['minimum_requis']}). **Les gains ci-dessus sont provisoires.** "
                 "Relancez avec les mêmes options dans quelques semaines (avec un autre `--sortie`) : la période ultérieure sera alors évaluée une fois.")

    L.append("\n## 8. Décision\n")
    gardee = r["version_retenue"]
    L.append(f"- Version retenue sur la validation : **{gardee}**" + (" (provisoire)." if r["provisoire"] else "."))
    L.append("- Le modèle actuel reste par défaut tant que la confirmation n'est pas faite." if r["provisoire"] else
             "- Remplacer le modèle par défaut seulement si la confirmation est positive.")
    L.append("\n## 9. Limites\n")
    L.append("- Fenêtres marquées « consultée dans hg_essai » : leurs scores ont déjà guidé le choix de la référence ; elles ne sont plus un test vierge.")
    L.append("- Cibles à 5 séances chevauchantes : peu d'observations indépendantes, les écarts de 1 à 2 points de BA sont fragiles.")
    L.append("- Marchés décalés d'une séance ; séries mensuelles en valeurs « vintage » (ALFRED) uniquement.")
    L.append(f"- Commande : `{r['commande']}`" if r["commande"] else "")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- données SYNTHÉTIQUES (tests / démonstration)
def dollar_taux_synthetiques(close: pd.Series, graine: int = 3, lien: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(graine)
    n = len(close)
    futur = np.sign(np.log(close.shift(-5) / close).fillna(0.0).to_numpy())
    rd = 0.004 * rng.standard_normal(n) + lien * 0.003 * futur
    return pd.DataFrame({"dollar": 100 * np.exp(np.cumsum(rd)),
                         "taux10": 3 + np.cumsum(0.02 * rng.standard_normal(n)) * 0.2,
                         "taux3m": 2 + np.cumsum(0.02 * rng.standard_normal(n)) * 0.2}, index=close.index)


def vintages_synthetiques(close: pd.Series, graine: int = 4) -> pd.DataFrame:
    """Série mensuelle fictive : première publication à ~16 j après le mois, puis révision à ~46 j."""
    rng = np.random.default_rng(graine)
    mois = pd.date_range(close.index[0] - pd.DateOffset(months=30), close.index[-1], freq="MS")
    niveau = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.01, len(mois))))
    lignes = []
    for d, v in zip(mois, niveau):
        lignes.append((d, d + pd.Timedelta(days=45), v * (1 + rng.normal(0, 0.003))))
        lignes.append((d, d + pd.Timedelta(days=75), v))
    return pd.DataFrame(lignes, columns=["date", "realtime_start", "valeur"])
