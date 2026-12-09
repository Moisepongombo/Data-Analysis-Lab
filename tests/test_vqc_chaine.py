import json

import numpy as np
import pandas as pd
import pytest

import vqc_cuivre.benchmark as bm
from vqc_cuivre.benchmark import Options, lancer
from vqc_cuivre.donnees import prix_synthetiques
from vqc_cuivre.modele import ModeleCuivre


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    sortie = tmp_path_factory.mktemp("vqc") / "rapide"
    utilises = []
    orig = bm.evaluer_vqc
    def espion(jeu, ctx, cfg, graine, etape, preds):
        utilises.append(np.asarray(ctx.val)); utilises.append(np.asarray(ctx.tr))
        return orig(jeu, ctx, cfg, graine, etape, preds)
    bm.evaluer_vqc = espion
    opts = Options(mode="rapide", sortie=sortie, graines=1, epoques=8, patience=4, budget_s=60, max_configs=3,
                   max_qubits=4, jours_test=120, jours_validation=80, n_plis=2, train_min=250)
    try:
        res = lancer(prix_synthetiques(800), opts)
    finally:
        bm.evaluer_vqc = orig
    return sortie, res, utilises, opts


def test_artefacts_et_rapport_signalent_les_donnees_synthetiques(run):
    sortie, res, *_ = run
    for f in ("rapport.md", "resultats.json", "configurations.csv", "ablations.csv", "modele/modele.json", "modele/poids_vqc.npz",
              "test_final.lock"):
        assert (sortie / f).exists(), f
    assert "DONNÉES SYNTHÉTIQUES" in (sortie / "rapport.md").read_text()
    assert res["synthetique"] is True and res["recharge_identique"] is True


def test_la_periode_finale_n_est_jamais_utilisee_pendant_la_recherche(run):
    sortie, res, utilises, opts = run
    n_lignes = 800 - 60 - 5
    debut_test = n_lignes - opts.jours_test
    assert utilises and all(u.max() < debut_test for u in utilises)


def test_l_evaluation_finale_ne_se_rejoue_pas(run):
    sortie, _, _, opts = run
    with pytest.raises(RuntimeError, match="déjà"):
        lancer(prix_synthetiques(800), opts)


def test_modele_rechargeable_meme_prediction_et_metadonnees_affichables(run):
    sortie, res, *_ = run
    close = prix_synthetiques(800)
    m = ModeleCuivre.charger(sortie / "modele")
    a, b = m.predire(close, pd.Timestamp("2026-11-23")), ModeleCuivre.charger(sortie / "modele").predire(close, pd.Timestamp("2026-11-23"))
    assert a == b
    for k in ("date_dernieres_donnees", "horizon_seances", "score_vqc", "version_modele", "score_est_probabilite", "statut"):
        assert k in a
    assert a["horizon_seances"] == 5 and a["statut"] == "expérimental" and a["version_modele"] == res["version_modele"]
    assert a["date_dernieres_donnees"] == str(close.index[-1].date())
    # la prédiction à t ne dépend pas de données postérieures : tronquer l'historique ne change pas le score à t
    t = close.index[-10]
    assert m.predire(close.loc[:t])["score_vqc"] == m.predire(pd.concat([close.loc[:t], close.loc[t:].iloc[1:] * 3]).loc[:t])["score_vqc"]


def test_integration_suivi_optionnelle_ne_casse_pas_le_journal(run):
    import suivi

    sortie, *_ = run
    close = prix_synthetiques(800)
    bilan = {"erreurs": {}}
    suivi.ajouter_vqc(bilan, close, sortie / "modele", pd.Timestamp("2026-11-23"))
    assert "vqc_cuivre" in bilan and not bilan["erreurs"]
    json.dumps(bilan, allow_nan=False)
    bilan2 = {"erreurs": {}}
    suivi.ajouter_vqc(bilan2, close, sortie / "inexistant", pd.Timestamp("2026-11-23"))
    assert "vqc_cuivre" not in bilan2 and "vqc" in bilan2["erreurs"]   # une panne du VQC n'interrompt pas la collecte
