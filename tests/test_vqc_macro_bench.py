import numpy as np
import pandas as pd
import pytest

import vqc_cuivre.macro_bench as mb
from vqc_cuivre.donnees import construire_jeu, prix_synthetiques
from vqc_cuivre.validation import plan_walk_forward


@pytest.fixture(scope="module")
def close():
    return prix_synthetiques(1500, graine=9)


def test_vintages_utilisent_la_valeur_en_vigueur_a_chaque_date():
    mois = pd.date_range("2022-01-01", periods=30, freq="MS")
    v0 = np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.02, 30)))
    lignes = [(d, d + pd.Timedelta(days=16), x) for d, x in zip(mois, v0)]           # première publication
    cible = mois[20]
    lignes.append((cible, cible + pd.Timedelta(days=60), v0[20] * 1.5))              # grosse révision plus tard
    vint = pd.DataFrame(lignes, columns=["date", "realtime_start", "valeur"])
    jours = pd.bdate_range("2023-01-02", "2025-06-30")
    f = mb.variables_vintage(jours, vint, "x")["x_chg3"]
    pub = cible + pd.Timedelta(days=16)
    avant_rev = jours[jours.searchsorted(pub + pd.Timedelta(days=10))]
    apres_rev = jours[jours.searchsorted(cible + pd.Timedelta(days=70))]
    avant_pub = jours[jours.searchsorted(pub - pd.Timedelta(days=3))]
    assert f.loc[avant_rev] == pytest.approx(np.log(v0[20]) - np.log(v0[17]))               # valeur d'origine
    assert f.loc[apres_rev] != pytest.approx(f.loc[avant_rev])                              # la révision n'apparaît qu'après sa date
    # avant la publication de l'observation 20 on voit encore l'observation 19 (pas de fuite)
    assert f.loc[avant_pub] == pytest.approx(np.log(v0[19]) - np.log(v0[16]))
    # modifier le futur ne change pas le passé
    v2 = vint.copy(); v2.loc[v2.date == mois[-1], "valeur"] *= 5
    f2 = mb.variables_vintage(jours, v2, "x")["x_chg3"]
    pd.testing.assert_series_equal(f.loc[: mois[-1] + pd.Timedelta(days=15)], f2.loc[: mois[-1] + pd.Timedelta(days=15)])


def test_dollar_taux_decales_d_une_seance(close):
    dt = mb.dollar_taux_synthetiques(close)
    f1 = mb.variables_dollar_taux(close.index, dt)
    k = 700
    dt2 = dt.copy(); dt2.iloc[k:] *= 3
    pd.testing.assert_frame_equal(f1.iloc[: k + 1], mb.variables_dollar_taux(close.index, dt2).iloc[: k + 1])


def test_csv_externe_refuse_une_publication_anterieure_a_l_observation(tmp_path):
    p = tmp_path / "x.csv"
    pd.DataFrame({"date_observation": ["2024-02-01"], "date_publication": ["2024-01-15"], "valeur": [50.0]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="précède"):
        mb.externe_csv(p)
    pd.DataFrame({"date_observation": ["2024-02-01"], "date": [1]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="manquantes"):
        mb.externe_csv(p)


def test_versions_et_placebos(close):
    dt = mb.dollar_taux_synthetiques(close)
    ex, gr = mb.construire_extras(close, dt, mb.vintages_synthetiques(close), {})
    jeu = construire_jeu(close, 5, ex)
    base = [c for c in jeu.X.columns if c not in ex.columns]
    v, diag = mb.definir_versions(base, gr)
    assert set(v["A"]) < set(v["B"]) < set(v["C"]) and len(base) == 14
    assert not any("placebo" in c for c in v["C"])                       # les placebos ne polluent pas C
    assert {"A+dollar", "A+taux", "A+placebo1", "A+placebo2", "B+indpro"} <= set(diag)
    assert not jeu.X.isna().any(axis=None)
    # les placebos sont réellement différents du dollar (régression : un décalage égal à la longueur redonnait le dollar)
    assert not np.allclose(ex["placebo1_dollar_mom20"].dropna().to_numpy()[:300], ex["dollar_mom20"].dropna().to_numpy()[:300])
    assert not ex["placebo1_dollar_mom20"].equals(ex["placebo2_dollar_mom20"])


def test_lr_ajustee_sur_l_entrainement_seulement(close):
    dt = mb.dollar_taux_synthetiques(close)
    ex, _ = mb.construire_extras(close, dt, None, {})
    jeu = construire_jeu(close, 5, ex)
    X, y = jeu.X, jeu.y
    plan = plan_walk_forward(len(X), 5, 0, 100, 3, 500)
    pli = plan.plis[0]
    m1 = mb.ajuster_lr(X, y, pli.train, 5)
    X2 = X.copy(); X2.iloc[pli.val[0]:] *= 50        # bouleverser validation/futur ne doit rien changer à l'ajustement
    m2 = mb.ajuster_lr(X2, y, pli.train, 5)
    assert (m1["k"], m1["C"], m1["seuil"], m1["variables"]) == (m2["k"], m2["C"], m2["seuil"], m2["variables"])
    np.testing.assert_allclose(m1["predict"](X.iloc[pli.val]), m2["predict"](X.iloc[pli.val]))


def test_decision_et_comparaison_sur_les_memes_fenetres():
    comp = lambda b, c, cb: {"B_vs_A": {"gain_repete": b}, "C_vs_A": {"gain_repete": c}, "C_vs_B": {"gain_repete": cb}}
    assert mb.decider(comp(False, False, False)) == "A"
    assert mb.decider(comp(True, False, False)) == "B"
    assert mb.decider(comp(True, True, False)) == "B"
    assert mb.decider(comp(True, True, True)) == "C"
    assert mb.decider(comp(False, True, True)) == "C"


@pytest.fixture(scope="module")
def run(close, tmp_path_factory):
    sortie = tmp_path_factory.mktemp("mb") / "hg"
    dt = mb.dollar_taux_synthetiques(close, lien=2.0)
    r = mb.lancer_macro(close, dt, sortie, mb.vintages_synthetiques(close), {}, gel_jusqu_au=str(close.index[-200].date()),
                        n_plis=4, jours_validation=100, train_min=400, confirmation_min=60, synthetique=True, commande="test")
    return sortie, r


def test_signal_plante_detecte_et_placebos_ignores(run):
    _, r = run
    assert r["comparaisons"]["B_vs_A"]["gain_repete"] and r["version_retenue"] in ("B", "C")
    assert not any(c["gain_repete"] for k, c in r["diagnostics"].items() if "placebo" in k)


def test_memes_dates_et_n_pour_toutes_les_versions(run):
    sortie, r = run
    d = pd.read_csv(sortie / "macro_par_fenetre.csv")
    t = d[d.version.isin(["A", "B", "C"])].pivot(index="pli", columns="version", values="n")
    assert (t.nunique(axis=1) == 1).all()
    dates = d[d.version.isin(["A", "B", "C"])].groupby("pli")[["debut_val", "fin_val"]].nunique()
    assert (dates == 1).all().all()


def test_purge_entre_entrainement_validation_et_confirmation(run, close):
    sortie, r = run
    conf = r["confirmation"]
    assert conf["statut"] == "évaluée une fois" and conf["n"] >= 60
    assert max(f["fin_val"] for f in r["fenetres"]) < conf["debut"]
    fen = pd.DataFrame(r["fenetres"])
    pos = lambda d: close.index.get_loc(pd.Timestamp(d))
    assert all(pos(c) > pos(f) + 5 for c, f in [(conf["debut"], fen.fin_val.iloc[-1])])      # cible de la dernière validation connue avant la confirmation


def test_confirmation_ne_se_rejoue_pas_et_sans_periode_les_gains_sont_provisoires(run, close, tmp_path):
    sortie, r = run
    dt = mb.dollar_taux_synthetiques(close, lien=2.0)
    with pytest.raises(RuntimeError, match="déjà"):
        mb.lancer_macro(close, dt, sortie, None, {}, gel_jusqu_au=str(close.index[-200].date()), n_plis=4, jours_validation=100, train_min=400)
    r2 = mb.lancer_macro(close, dt, tmp_path / "sans", None, {}, gel_jusqu_au=str(close.index[-3].date()), n_plis=4,
                         jours_validation=100, train_min=400)
    assert r2["provisoire"] and r2["confirmation"]["statut"] == "non disponible"
    assert r2["c_identique_a_b"]                                           # pas de série vérifiable → C = B, dit explicitement
    assert "provisoires" in (tmp_path / "sans" / "macro_rapport.md").read_text()


def test_commande_tableau_affiche_A_B_C(run, capsys):
    from vqc_cuivre.cli import main

    sortie, _ = run
    main(["tableau", "--dossier", str(sortie)])
    out = capsys.readouterr().out
    for mot in ("DONNÉES SYNTHÉTIQUES", "| A |", "| B |", "| C |", "Δ BA vs A", "source", "écartée", "Variables retenues", "Décision"):
        assert mot in out


def test_trous_de_donnees_de_marche_comblés_sans_fuite_et_erreur_explicite(close):
    dt = mb.dollar_taux_synthetiques(close)
    trou = dt.drop(dt.index[800:807])                       # 7 jours sans cotation pour tous les marchés
    ex, _ = mb.construire_extras(close, trou, None, {})
    jeu = construire_jeu(close, 5, ex)                       # ne doit plus lever d'erreur
    assert not jeu.X.isna().any(axis=None)
    long = dt.drop(dt.index[800:830])                        # trou de 30 jours : on refuse, en disant où
    ex2, _ = mb.construire_extras(close, long, None, {})
    with pytest.raises(ValueError, match="dollar_mom5"):
        construire_jeu(close, 5, ex2)


def test_jours_feries_us_le_dollar_cote_mais_pas_les_taux(close):
    """Régression : sur données réelles, les taux étaient NaN les jours fériés US où le dollar cotait."""
    dt = mb.dollar_taux_synthetiques(close)
    for i in (500, 900, 1100):                      # jours où seuls les taux manquent
        dt.iloc[i, dt.columns.get_loc("taux10")] = np.nan
        dt.iloc[i, dt.columns.get_loc("taux3m")] = np.nan
    ex, gr = mb.construire_extras(close, dt, None, {})
    jeu = construire_jeu(close, 5, ex)
    assert not jeu.X.isna().any(axis=None)
    assert not ex.loc[jeu.X.index[0]:].drop(columns=[c for c in ex if "placebo" in c], errors="ignore").isna().any(axis=None)


def test_horizon_20_avec_test_final_reserve_vu_une_fois(close, tmp_path):
    dt = mb.dollar_taux_synthetiques(close, lien=0.0)
    r = mb.lancer_macro(close, dt, tmp_path / "h20", mb.vintages_synthetiques(close), {}, n_plis=4, jours_validation=100,
                        train_min=400, synthetique=True, horizon=20, test_final=150)
    assert r["horizon"] == 20 and r["cible"] == "close[t+20] > close[t]"
    c = r["confirmation"]
    assert c["statut"] == "évaluée une fois" and c["n"] == 150 and "jamais consultés" in c["type"]
    # purge à 20 séances : la dernière cible de validation est connue avant le début du test final
    pos = lambda d: close.index.get_loc(pd.Timestamp(d))
    assert pos(r["fenetres"][-1]["fin_val"]) + 20 < pos(c["debut"])
    assert "t+20" in (tmp_path / "h20" / "macro_rapport.md").read_text()
    with pytest.raises(RuntimeError, match="déjà"):
        mb.lancer_macro(close, dt, tmp_path / "h20", None, {}, n_plis=4, jours_validation=100, train_min=400, horizon=20, test_final=150)
