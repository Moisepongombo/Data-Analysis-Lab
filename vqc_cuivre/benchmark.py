"""Recherche progressive du VQC, comparaison aux références, ablations, évaluation finale unique."""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import HORIZON, __version__
from .donnees import Jeu, construire_jeu
from .metriques import bootstrap_diff_ba, calibration, choisir_seuil, evaluer
from .modele import ModeleCuivre, meta_base, nouvelle_version
from .pretraitement import Pretraitement
from .references import Majoritaire, probas_chronos, references
from .validation import Plan, plan_walk_forward, separer_interne
from .vqc import INITS, INTRICATIONS, VQC, ConfigVQC


@dataclass
class Options:
    mode: str = "rapide"
    sortie: Path = Path("resultats_vqc")
    graines: int = 2
    epoques: int = 25
    patience: int = 8
    budget_s: float = 120.0
    max_configs: int = 6
    max_qubits: int = 4
    jours_test: int = 150
    jours_validation: int = 100
    n_plis: int = 3
    train_min: int = 300
    inclure_chronos: bool = False
    tolerance_ba: float = 0.01     # écart de balanced accuracy « proche »
    penalite_instabilite: float = 0.5


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- contextes par pli
@dataclass
class Ctx:
    nom: str
    pre: Pretraitement
    tr: np.ndarray
    iv: np.ndarray
    val: np.ndarray


def construire_ctx(jeu: Jeu, nom: str, train: np.ndarray, val: np.ndarray) -> Ctx:
    tr, iv = separer_interne(train, jeu.horizon)
    pre = Pretraitement().fit(jeu.X.iloc[train], jeu.y[train])  # ajusté sur la seule fenêtre d'entraînement
    return Ctx(nom, pre, tr, iv, val)


def _ajuster_vqc(jeu: Jeu, ctx: Ctx, cfg: ConfigVQC, graine: int):
    k = cfg.n_qubits
    A = lambda idx: ctx.pre.angles(jeu.X.iloc[idx], k)
    m = VQC(cfg, graine).fit(A(ctx.tr), jeu.y[ctx.tr], A(ctx.iv), jeu.y[ctx.iv])
    seuil = choisir_seuil(jeu.y[ctx.iv], m.predict_proba(A(ctx.iv)))  # seuil : validation interne seulement
    return m, seuil, A


def evaluer_vqc(jeu, ctx, cfg, graine, etape, preds):
    m, seuil, A = _ajuster_vqc(jeu, ctx, cfg, graine)
    Av = A(ctx.val)
    p = m.predict_proba(Av)
    preds[(cfg.nom(), ctx.nom, graine)] = (ctx.val, p)
    r = evaluer(jeu.y[ctx.val], p, seuil)
    r.update(famille="vqc", modele=cfg.nom(), pli=ctx.nom, graine=graine, seuil=seuil, etape=etape,
             temps_s=m.historique["temps_entrainement_s"], latence_ms=m.latence_ms(Av),
             n_params=cfg.n_params, params_entrainables=cfg.n_params_entrainables,
             epoques=m.historique["epoques_effectives"])
    return r


# ---------------------------------------------------------------- sélection
def tableau_configs(df: pd.DataFrame, opts: Options) -> pd.DataFrame:
    """Une ligne par configuration : moyenne par pli (sur les graines) → moyenne/écart-type entre plis."""
    v = df[df.famille == "vqc"]
    par_pli = v.groupby(["modele", "pli"]).agg(ba=("balanced_accuracy", "mean")).reset_index()
    g = par_pli.groupby("modele").ba.agg(ba_moy="mean", ba_std="std").fillna(0.0)
    aut = v.groupby("modele").agg(brier=("brier", "mean"), log_loss=("log_loss", "mean"), temps_s=("temps_s", "mean"),
                                  latence_ms=("latence_ms", "mean"), n_params=("n_params", "first"),
                                  n_graines=("graine", "nunique"), n_plis=("pli", "nunique"))
    t = g.join(aut)
    t["ba_ajustee"] = t.ba_moy - opts.penalite_instabilite * t.ba_std
    return t.sort_values("ba_ajustee", ascending=False)


def selectionner(df: pd.DataFrame, opts: Options):
    """Meilleure BA ajustée (moyenne − 0,5·écart-type entre plis) ; parmi les configurations à moins de
    `tolerance_ba` de la meilleure, on retient la plus simple (moins de paramètres, puis moins de temps)."""
    t = tableau_configs(df, opts)
    eligibles = t[t.ba_ajustee >= t.ba_ajustee.max() - opts.tolerance_ba]
    nom = eligibles.sort_values(["n_params", "temps_s"]).index[0]
    return nom, t, list(eligibles.index)


# ---------------------------------------------------------------- recherche progressive
def estimer_temps(jeu, ctx, cfg, opts) -> float:
    """Chronomètre 2 pas d'entraînement pour prévoir le coût d'une configuration (plafond de budget)."""
    c = replace(cfg, epoques=2, patience=2)
    t0 = time.perf_counter()
    _ajuster_vqc(jeu, ctx, c, 0)
    par_epoque = (time.perf_counter() - t0) / 2
    return par_epoque * cfg.epoques * 0.7 * opts.graines * opts.n_plis


def rechercher(jeu, ctxs, opts, preds):
    t_debut = time.perf_counter()
    lignes, testees, plafonnees = [], {}, []
    base = ConfigVQC(n_qubits=2, n_couches=1, reupload=False, intrication="anneau_cnot", init="normale",
                     epoques=opts.epoques, patience=opts.patience)

    def tester(cfg, etape):
        if cfg.nom() in testees:
            return
        ecoule = time.perf_counter() - t_debut
        if len(testees) >= opts.max_configs:
            plafonnees.append((cfg.nom(), "nombre maximal de configurations atteint"))
            return
        est = estimer_temps(jeu, ctxs[0], cfg, opts) if testees else 0.0
        if ecoule + est > opts.budget_s:
            plafonnees.append((cfg.nom(), f"budget de calcul (écoulé {ecoule:.0f}s + estimé {est:.0f}s > {opts.budget_s:.0f}s)"))
            return
        for ctx in ctxs:
            for g in range(opts.graines):
                lignes.append(evaluer_vqc(jeu, ctx, cfg, g, etape, preds))
        testees[cfg.nom()] = cfg
        df = pd.DataFrame(lignes)
        t = tableau_configs(df, opts)
        log(f"  [{etape}] {cfg.nom():46s} BA={t.loc[cfg.nom(), 'ba_moy']:.3f} ±{t.loc[cfg.nom(), 'ba_std']:.3f} "
            f"({t.loc[cfg.nom(), 'temps_s']:.1f}s/ajustement)")

    def meilleure():
        return testees[selectionner(pd.DataFrame(lignes), opts)[0]]

    log("Recherche progressive (plafonnée) :")
    tester(base, "S0 base 2q/1c")
    for q in (4, 6):                                   # S1 : nombre de qubits
        if q <= opts.max_qubits:
            tester(replace(base, n_qubits=q), "S1 qubits")
    best = meilleure()
    for L in (2, 3):                                   # S2 : profondeur
        tester(replace(best, n_couches=L), "S2 couches")
    best = meilleure()
    for L in sorted({best.n_couches, 2, 3}):           # S3 : ré-encodage des variables
        if L > 1:
            tester(replace(best, n_couches=L, reupload=True), "S3 re-uploading")
    best = meilleure()
    for e in INTRICATIONS:                             # S4 : portes d'intrication
        if e != best.intrication and not (e == "complete_cz" and best.n_qubits > 4):
            tester(replace(best, intrication=e), "S4 intrication")
    best = meilleure()
    for i in INITS:                                    # S5 : initialisations
        if i != best.init:
            tester(replace(best, init=i), "S5 initialisation")
    return pd.DataFrame(lignes), testees, plafonnees


# ---------------------------------------------------------------- références + Chronos
def evaluer_references(jeu, ctxs, opts, preds, chronos):
    lignes = []
    for ctx in ctxs:
        Xtr, Xiv, Xv = (jeu.X.iloc[i] for i in (ctx.tr, ctx.iv, ctx.val))
        for ref in references(k_vqc=opts.k_reference):
            t0 = time.perf_counter()
            ref.ajuster(ctx.pre, Xtr, jeu.y[ctx.tr], Xiv, jeu.y[ctx.iv])
            dt = time.perf_counter() - t0
            p = ref.predict_proba(ctx.pre, Xv)
            preds[(ref.nom, ctx.nom, 0)] = (ctx.val, p)
            r = evaluer(jeu.y[ctx.val], p, ref.seuil)
            r.update(famille="reference", modele=ref.nom, pli=ctx.nom, graine=0, seuil=ref.seuil, temps_s=dt,
                     latence_ms=np.nan, n_params=np.nan, params_entrainables=np.nan, epoques=np.nan, etape="référence")
            lignes.append(r)
        if chronos is not None:
            p = chronos(jeu.X.index[ctx.val])
            preds[("chronos2_actuel", ctx.nom, 0)] = (ctx.val, p)
            r = evaluer(jeu.y[ctx.val], p, 0.5)
            r.update(famille="reference", modele="chronos2_actuel", pli=ctx.nom, graine=0, seuil=0.5, temps_s=np.nan,
                     latence_ms=np.nan, n_params=np.nan, params_entrainables=np.nan, epoques=np.nan, etape="référence")
            lignes.append(r)
    return pd.DataFrame(lignes)


def charger_chronos(jeu, opts, sortie: Path):
    """Modèle actuel du projet (Chronos-2) converti en probabilité de hausse à 5 séances. Optionnel."""
    if not opts.inclure_chronos:
        return None, "non demandé (--chronos)"
    try:
        from chronos import Chronos2Pipeline

        pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    except Exception as e:  # poids indisponibles, dépendances absentes…
        return None, f"indisponible : {type(e).__name__}: {str(e)[:120]}"
    cache_fichier = sortie / "cache_chronos.csv"
    cache = {}
    if cache_fichier.exists():
        c = pd.read_csv(cache_fichier, parse_dates=["date"])
        cache = dict(zip(c.date, c.proba))

    def f(dates):
        manque = [d for d in dates if d not in cache]
        if manque:
            for d, p in zip(manque, probas_chronos(pipe, jeu.close, manque, jeu.horizon)):
                cache[d] = p
            pd.DataFrame({"date": list(cache), "proba": list(cache.values())}).to_csv(cache_fichier, index=False)
        return np.array([cache[d] for d in dates])

    return f, "ok"


# ---------------------------------------------------------------- ablations
def ablations(jeu, ctxs, best: ConfigVQC, df_search, opts, preds):
    variantes = {"meilleur_circuit": best, "sans_intrication": replace(best, intrication="aucune"),
                 "circuit_gele": replace(best, gele=True)}
    rows = {}
    for nom, cfg in variantes.items():
        deja = df_search[df_search.modele == cfg.nom()]
        if len(deja):
            rows[nom] = deja
        else:
            rows[nom] = pd.DataFrame([evaluer_vqc(jeu, c, cfg, g, f"ablation:{nom}", preds)
                                      for c in ctxs for g in range(opts.graines)])
    ref = rows["meilleur_circuit"].set_index(["pli", "graine"]).balanced_accuracy
    out = []
    for nom, d in rows.items():
        s = d.set_index(["pli", "graine"]).balanced_accuracy
        diff = (s - ref).dropna()
        out.append({"variante": nom, "configuration": variantes[nom].nom(),
                    "ba_moy": float(d.groupby("pli").balanced_accuracy.mean().mean()),
                    "ba_std_plis": float(d.groupby("pli").balanced_accuracy.mean().std()),
                    "delta_vs_meilleur": float(diff.mean()) if len(diff) else 0.0,
                    "brier": float(d.brier.mean()), "log_loss": float(d.log_loss.mean()),
                    "params_entrainables": int(variantes[nom].n_params_entrainables), "temps_s": float(d.temps_s.mean())})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- évaluation finale (UNE fois)
def evaluation_finale(jeu, plan, best, df_search, preds, opts, sortie, chronos, chronos_statut):
    verrou = sortie / "test_final.lock"
    if verrou.exists():
        raise RuntimeError(f"La période finale a déjà été utilisée ({verrou}). Pour une nouvelle expérience, "
                           "utilisez un autre dossier --sortie : l'évaluation finale ne se rejoue pas.")
    # graine retenue d'après la VALIDATION seulement
    v = df_search[(df_search.modele == best.nom())].groupby("graine").balanced_accuracy.mean()
    graine = int(v.idxmax())
    ctx = construire_ctx(jeu, "final", plan.dev, plan.test)
    m, seuil, A = _ajuster_vqc(jeu, ctx, best, graine)
    y_test = jeu.y[plan.test]
    p_vqc = m.predict_proba(A(plan.test))
    resultats = {"vqc": (p_vqc, seuil, evaluer(y_test, p_vqc, seuil))}
    refs = references(k_vqc=best.n_qubits)
    for ref in refs:
        ref.ajuster(ctx.pre, jeu.X.iloc[ctx.tr], jeu.y[ctx.tr], jeu.X.iloc[ctx.iv], jeu.y[ctx.iv])
        p = ref.predict_proba(ctx.pre, jeu.X.iloc[plan.test])
        resultats[ref.nom] = (p, ref.seuil, evaluer(y_test, p, ref.seuil))
    if chronos is not None:
        p = chronos(jeu.X.index[plan.test])
        resultats["chronos2_actuel"] = (p, 0.5, evaluer(y_test, p, 0.5))
    verrou.write_text(json.dumps({"utilise_le": pd.Timestamp.now().isoformat(), "config": best.nom(), "graine": graine}))

    # calibration : prédictions hors échantillon des plis de validation (même configuration et même graine)
    pooled = [(preds[(best.nom(), c, graine)]) for c in sorted({k[1] for k in preds if k[0] == best.nom() and k[2] == graine})]
    yv = np.concatenate([jeu.y[idx] for idx, _ in pooled])
    pv = np.concatenate([p for _, p in pooled])
    calib = calibration(yv, pv, float(jeu.y[plan.dev].mean()))

    classiques = {k: r for k, r in resultats.items() if k != "vqc"}
    meilleur_ref = max(classiques, key=lambda k: classiques[k][2]["balanced_accuracy"])
    lo, hi = bootstrap_diff_ba(y_test, p_vqc, seuil, classiques[meilleur_ref][0], classiques[meilleur_ref][1])
    d = resultats["vqc"][2]["balanced_accuracy"] - classiques[meilleur_ref][2]["balanced_accuracy"]
    if lo > 0:
        verdict = "SUPÉRIEUR à la meilleure référence (IC 95 % de l'écart > 0)"
    elif d > 0:
        verdict = "légèrement au-dessus de la meilleure référence mais NON DISTINGUABLE (l'IC 95 % de l'écart contient 0)"
    elif hi < 0:
        verdict = "INFÉRIEUR à la meilleure référence"
    else:
        verdict = "NON SUPÉRIEUR à la meilleure référence (écart ≤ 0, IC 95 % contenant 0)"
    return {"graine": graine, "seuil": seuil, "resultats": {k: v[2] for k, v in resultats.items()}, "calibration": calib,
            "meilleure_reference": meilleur_ref, "ecart_ba": d, "ic95_ecart": [lo, hi], "verdict": verdict,
            "modele": m, "ctx": ctx, "chronos_statut": chronos_statut, "latence_ms": m.latence_ms(A(plan.test))}


# ---------------------------------------------------------------- rapport
def _md(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(fmt.get(c, lambda x: x)(r[c])) if pd.notna(r[c]) else "—" for c in cols) + " |")
    return "\n".join(out)


def ecrire_rapport(sortie, opts, jeu, plan, df_all, table, eligibles, retenue, plafonnees, abl, fin, duree, verif):
    f3, f2, f1 = (lambda x: f"{x:.3f}"), (lambda x: f"{x:.2f}"), (lambda x: f"{x:.1f}")
    syn = jeu.synthetique
    L = []
    L.append(f"# Rapport VQC cuivre — mode « {opts.mode} »\n")
    if syn:
        L.append("> ⚠️ **DONNÉES SYNTHÉTIQUES.** Ces résultats vérifient uniquement le bon fonctionnement de la chaîne. "
                 "Ils ne disent RIEN sur le cuivre ni sur l'intérêt prédictif du VQC. Le benchmark réel reste à exécuter.\n")
    L.append(f"- Versions : vqc_cuivre {__version__}, simulateur PennyLane `default.qubit` (statevector, aucun matériel quantique).")
    L.append(f"- Cible : `close[t+{jeu.horizon}] > close[t]` ; lignes sans cible connue exclues de l'entraînement.")
    L.append(f"- Données : {jeu.close.index[0].date()} → {jeu.close.index[-1].date()} ({len(jeu.X)} lignes étiquetées). "
             f"Plis walk-forward : {plan.meta['n_plis']} × {plan.meta['jours_validation']} séances, entraînement extensible, purge de {plan.horizon} séances ; "
             f"période finale réservée : {plan.meta['jours_test']} séances.")
    L.append(f"- Variables : {len(jeu.X.columns)} dont {len(jeu.exog_cols)} macro/inter-marchés "
             f"({', '.join(jeu.exog_cols) if jeu.exog_cols else 'clôtures du cuivre seules'}). Toutes les références utilisent les mêmes variables.")
    L.append(f"- Budget : {opts.graines} graines, {opts.epoques} époques max, budget {opts.budget_s:.0f}s, durée réelle {duree:.0f}s.\n")
    L.append("## 1. Recherche d'architecture (validation walk-forward, moyenne sur les graines)\n")
    t = table.reset_index()[["modele", "ba_moy", "ba_std", "ba_ajustee", "brier", "log_loss", "n_params", "temps_s", "latence_ms"]]
    L.append(_md(t, {"ba_moy": f3, "ba_std": f3, "ba_ajustee": f3, "brier": f3, "log_loss": f3, "n_params": lambda x: str(int(x)),
                     "temps_s": f2, "latence_ms": f2}))
    L.append(f"\n**Retenue : `{retenue}`**. Règle : meilleure BA ajustée (moyenne − {opts.penalite_instabilite}·écart-type entre plis) ; "
             f"parmi les configurations à moins de {opts.tolerance_ba:.2f} de la meilleure ({len(eligibles)} éligible(s)), la plus simple.")
    if plafonnees:
        L.append("\nConfigurations non testées (plafond) :\n" + "\n".join(f"- `{n}` — {m}" for n, m in plafonnees))
    L.append("\n## 2. Références sur les mêmes plis de validation\n")
    refs = df_all[df_all.famille == "reference"].groupby("modele").agg(
        ba_moy=("balanced_accuracy", "mean"), ba_std=("balanced_accuracy", "std"), brier=("brier", "mean"), log_loss=("log_loss", "mean")).reset_index()
    best_row = table.loc[[retenue]].reset_index()[["modele", "ba_moy", "ba_std", "brier", "log_loss"]]
    L.append(_md(pd.concat([best_row.assign(modele="VQC retenu"), refs]), {k: f3 for k in ("ba_moy", "ba_std", "brier", "log_loss")}))
    L.append("\n### Résultats par fenêtre (balanced accuracy)\n")
    pv = df_all.groupby(["modele", "pli"]).balanced_accuracy.mean().unstack("pli")
    sel = pv.loc[[retenue] + [m for m in pv.index if m in set(refs.modele)]].reset_index()
    sel["modele"] = sel["modele"].replace({retenue: "VQC retenu"})
    L.append(_md(sel, {c: f3 for c in sel.columns if c != "modele"}))
    L.append("\n## 3. Ablations (mêmes plis, mêmes graines)\n")
    L.append(_md(abl, {"ba_moy": f3, "ba_std_plis": f3, "delta_vs_meilleur": lambda x: f"{x:+.3f}", "brier": f3, "log_loss": f3, "temps_s": f2}))
    L.append("\n## 4. Évaluation finale — période réservée, évaluée UNE seule fois\n")
    res = pd.DataFrame(fin["resultats"]).T.reset_index().rename(columns={"index": "modele"})
    res["modele"] = res["modele"].replace({"vqc": f"VQC retenu ({retenue})"})
    L.append(_md(res[["modele", "balanced_accuracy", "brier", "log_loss", "n"]],
                 {"balanced_accuracy": f3, "brier": f3, "log_loss": f3, "n": lambda x: str(int(x))}))
    L.append(f"\n- Seuil du VQC (choisi sur la validation interne) : {fin['seuil']:.2f}")
    L.append(f"- Meilleure référence : `{fin['meilleure_reference']}` ; écart de BA = {fin['ecart_ba']:+.3f} "
             f"(IC 95 % bootstrap par blocs : [{fin['ic95_ecart'][0]:+.3f} ; {fin['ic95_ecart'][1]:+.3f}])")
    L.append(f"- **Verdict : le VQC est {fin['verdict']}.**")
    L.append(f"- Modèle actuel (Chronos-2) : {fin['chronos_statut']}.")
    c = fin["calibration"]
    L.append(f"- Calibration (hors échantillon, plis de validation) : ECE = {c['ece']:.3f}, Brier = {c['brier']:.3f} vs {c['brier_taux_de_base']:.3f} "
             f"(taux de base), n = {c['n']} → **{'score présentable comme probabilité' if c['probabilite_calibree'] else 'score NON calibré : afficher un « score », pas une probabilité'}**.")
    L.append("\n## 5. Coût de calcul\n")
    L.append(f"- Paramètres (retenu) : {int(table.loc[retenue, 'n_params'])} dont tête classique {retenue.split('q')[0]}+1 ; "
             f"temps d'entraînement moyen {table.loc[retenue, 'temps_s']:.2f}s ; latence de prédiction {fin['latence_ms']:.2f} ms/exemple (simulateur CPU).")
    L.append(f"- Rechargement du modèle sauvegardé : {verif}")
    L.append("\n## 6. Limites\n")
    L.append("- Un meilleur score sur simulateur classique n'est PAS une preuve d'avantage quantique : le circuit est simulé sur CPU, "
             "et un modèle classique aussi petit pourrait faire aussi bien.")
    L.append("- Les cibles à 5 séances se chevauchent : l'échantillon effectif est plus petit que le nombre de lignes ; les écarts de quelques points de BA sont fragiles.")
    L.append("- Variables construites uniquement à partir des clôtures (compatibles avec `suivi.prix_cuivre()`), sans données macro à date de publication.")
    L.append("- HG=F est une série de contrats à terme continue : effets de roulement possibles.")
    L.append("- Avec 1 couche, les portes CZ (chaîne/complète) appliquées juste avant la mesure Pauli-Z commutent avec elle : "
             "elles sont équivalentes à « sans intrication » (résultats identiques attendus). Seul le CNOT en anneau change les <Z>.")
    (sortie / "rapport.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- orchestration
def lancer(close: pd.Series, opts: Options, exog: pd.DataFrame | None = None, macro_config: dict | None = None) -> dict:
    t0 = time.perf_counter()
    sortie = Path(opts.sortie)
    if (sortie / "test_final.lock").exists():  # vérifié AVANT tout nettoyage : le verrou ne doit jamais être effacé
        raise RuntimeError(f"Dossier {sortie} déjà utilisé pour une évaluation finale : choisissez un autre --sortie.")
    if opts.mode == "rapide" and sortie.exists():
        shutil.rmtree(sortie)
    sortie.mkdir(parents=True, exist_ok=True)

    jeu = construire_jeu(close, HORIZON, exog)
    jeu.macro_config = macro_config
    log(f"Données : {len(jeu.X)} lignes étiquetées, {len(jeu.live)} sans cible (exclues) — "
        f"{'SYNTHÉTIQUES' if jeu.synthetique else 'réelles'}")
    plan = plan_walk_forward(len(jeu.X), jeu.horizon, opts.jours_test, opts.jours_validation, opts.n_plis, opts.train_min)
    ctxs = [construire_ctx(jeu, p.nom, p.train, p.val) for p in plan.plis]
    opts.k_reference = 4  # nombre de variables de la régression logistique restreinte (mis à jour après sélection)

    chronos, chronos_statut = charger_chronos(jeu, opts, sortie)
    preds: dict = {}
    df_search, testees, plafonnees = rechercher(jeu, ctxs, opts, preds)
    retenue, table, eligibles = selectionner(df_search, opts)
    best = testees[retenue]
    log(f"Configuration retenue : {retenue}")
    opts.k_reference = best.n_qubits
    df_refs = evaluer_references(jeu, ctxs, opts, preds, chronos)
    abl = ablations(jeu, ctxs, best, df_search, opts, preds)
    df_all = pd.concat([df_search, df_refs, abl.rename(columns={}).iloc[0:0]], ignore_index=True)
    fin = evaluation_finale(jeu, plan, best, df_search, preds, opts, sortie, chronos, chronos_statut)

    # sauvegarde + vérification de rechargement
    modele_meta = meta_base(nouvelle_version(best.vers_dict(), str(jeu.close.index[-1].date()), fin["graine"]), jeu, best,
                            fin["seuil"], fin["resultats"]["vqc"], fin["calibration"], fin["graine"],
                            fin["ctx"].pre.noms_selection(best.n_qubits))
    modele = ModeleCuivre(fin["ctx"].pre, fin["modele"], fin["seuil"], modele_meta)
    dossier_modele = sortie / "modele"
    modele.sauvegarder(dossier_modele)
    recharge = ModeleCuivre.charger(dossier_modele)
    Xt = jeu.X.iloc[plan.test]
    ecart = float(np.max(np.abs(modele.scores(Xt) - recharge.scores(Xt))))
    verif = f"écart maximal des scores = {ecart:.2e} sur {len(Xt)} exemples ({'identique' if ecart < 1e-12 else 'DIFFÉRENT'})"
    log("Rechargement :", verif)

    df_all.to_csv(sortie / "resultats_par_graine_et_pli.csv", index=False)
    table.to_csv(sortie / "configurations.csv")
    abl.to_csv(sortie / "ablations.csv", index=False)
    duree = time.perf_counter() - t0
    ecrire_rapport(sortie, opts, jeu, plan, df_all, table, eligibles, retenue, plafonnees, abl, fin, duree, verif)
    resume = {"retenue": retenue, "verdict": fin["verdict"], "test": fin["resultats"], "calibration": fin["calibration"],
              "ablations": abl.to_dict("records"), "duree_s": duree, "recharge_identique": ecart < 1e-12,
              "synthetique": jeu.synthetique, "version_modele": modele.version}
    (sortie / "resultats.json").write_text(json.dumps(resume, indent=2, ensure_ascii=False, default=float))
    return resume
