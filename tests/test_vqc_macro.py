import numpy as np
import pandas as pd
import pytest

from vqc_cuivre.benchmark import Options, lancer
from vqc_cuivre.donnees import construire_jeu, prix_synthetiques, variables
from vqc_cuivre.macro import MARCHES, marches_synthetiques, variables_exogenes, variables_fred
from vqc_cuivre.modele import ModeleCuivre


@pytest.fixture(scope="module")
def close():
    return prix_synthetiques(700, graine=5)


def test_marches_aucune_fuite_du_futur_ni_de_la_seance_courante(close):
    m = marches_synthetiques(close)
    k = 400
    f1 = variables_exogenes(close, m)
    m2 = m.copy()
    m2.iloc[k:] = m2.iloc[k:] * 3.0                      # on bouleverse le marché à partir de t=k (inclus)
    f2 = variables_exogenes(close, m2)
    pd.testing.assert_frame_equal(f1.iloc[: k + 1], f2.iloc[: k + 1])   # la ligne k ne voit même pas le marché du jour k


def test_ratios_cuivre_n_utilisent_pas_le_cuivre_futur(close):
    m = marches_synthetiques(close)
    k = 450
    c2 = close.copy(); c2.iloc[k:] = c2.iloc[k:] * 2.0
    pd.testing.assert_frame_equal(variables_exogenes(close, m).iloc[: k + 1], variables_exogenes(c2, m).iloc[: k + 1])


def test_fred_respecte_le_delai_de_publication():
    idx = pd.date_range("2022-01-01", periods=60, freq="MS")
    x = pd.Series(np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.02, 60))), index=idx)
    fred = pd.DataFrame({"INDPRO": x})
    jours = pd.bdate_range("2025-01-01", "2026-12-31")
    f = variables_fred(jours, fred, {"INDPRO": 45})["indpro_chg3"]
    ref = np.log(x) - np.log(x).shift(3)
    mars, fevrier = pd.Timestamp("2025-03-01"), pd.Timestamp("2025-02-01")
    # 40 jours après le 1er mars : la valeur de mars n'est PAS publiée → on voit encore celle de février
    t_avant = jours[jours.searchsorted(mars + pd.Timedelta(days=40))]
    assert f.loc[t_avant] == pytest.approx(ref.loc[fevrier])
    # bien après la publication (+45 j) : on voit celle de mars
    t_apres = jours[jours.searchsorted(mars + pd.Timedelta(days=50))]
    assert f.loc[t_apres] == pytest.approx(ref.loc[mars])
    # modifier la dernière observation (future) ne change rien au passé
    fred2 = fred.copy(); fred2.iloc[-1] *= 10
    f2 = variables_fred(jours, fred2, {"INDPRO": 45})["indpro_chg3"]
    pd.testing.assert_series_equal(f.loc[:"2026-09-30"], f2.loc[:"2026-09-30"])


def test_jeu_avec_macro_coupe_le_debut_et_ne_garde_aucun_nan(close):
    m = marches_synthetiques(close).iloc[150:]            # marchés disponibles seulement à partir de la séance 150
    exog = variables_exogenes(close, m)
    jeu = construire_jeu(close, 5, exog)
    assert not jeu.X.isna().any(axis=None) and jeu.X.index[0] > close.index[150]
    assert set(jeu.exog_cols) <= set(jeu.X.columns) and len(jeu.exog_cols) > 5
    assert len(jeu.X) == len(jeu.y)
    base = construire_jeu(close, 5)
    assert len(jeu.X) < len(base.X) and list(base.X.columns) == list(variables(close).columns)   # mode sans macro inchangé


def test_chaine_complete_avec_macro_sauvegarde_et_prediction(close, tmp_path):
    exog = variables_exogenes(close, marches_synthetiques(close))
    opts = Options(mode="rapide", sortie=tmp_path / "m", graines=1, epoques=6, patience=3, budget_s=40, max_configs=2,
                   max_qubits=4, jours_test=100, jours_validation=70, n_plis=2, train_min=250)
    res = lancer(close, opts, exog, {"marches": list(MARCHES), "fred": []})
    assert res["recharge_identique"] and "macro" in (tmp_path / "m" / "rapport.md").read_text()
    m = ModeleCuivre.charger(tmp_path / "m" / "modele")
    assert m.meta["variables_macro"] and m.meta["macro_config"]["marches"]
    r1 = m.predire(close, exog=exog, maintenant=pd.Timestamp("2026-11-23"))
    r2 = ModeleCuivre.charger(tmp_path / "m" / "modele").predire(close, exog=exog, maintenant=pd.Timestamp("2026-11-23"))
    assert r1 == r2 and r1["statut"] == "expérimental"


def test_commande_tableau(close, tmp_path, capsys):
    from vqc_cuivre.cli import main

    exog = variables_exogenes(close, marches_synthetiques(close))
    opts = Options(mode="rapide", sortie=tmp_path / "t", graines=1, epoques=5, patience=3, budget_s=30, max_configs=2,
                   max_qubits=4, jours_test=100, jours_validation=70, n_plis=2, train_min=250)
    lancer(close, opts, exog, {"marches": list(MARCHES), "fred": []})
    capsys.readouterr()
    main(["tableau", "--dossier", str(tmp_path / "t")])
    out = capsys.readouterr().out
    assert "pli1" in out and "pli2" in out and "Utilisées par le VQC" in out and "macro" in out and "SYNTHÉTIQUES" in out
