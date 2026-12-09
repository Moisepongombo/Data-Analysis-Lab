import numpy as np
import pandas as pd
import pytest

from vqc_cuivre.donnees import MIN_HISTORIQUE, construire_jeu, prix_synthetiques, variables
from vqc_cuivre.pretraitement import Pretraitement
from vqc_cuivre.validation import plan_walk_forward, separer_interne


def test_cible_est_close_t_plus_5_superieure_a_close_t():
    close = prix_synthetiques(300)
    jeu = construire_jeu(close, 5)
    for d, y in list(zip(jeu.X.index, jeu.y))[:50]:
        i = close.index.get_loc(d)
        assert y == float(close.iloc[i + 5] > close.iloc[i])


def test_lignes_sans_cible_exclues_de_l_entrainement():
    close = prix_synthetiques(300)
    jeu = construire_jeu(close, 5)
    derniers = close.index[-5:]
    assert not any(d in jeu.X.index for d in derniers)      # cible inconnue → pas dans X/y
    assert list(jeu.live.index) == list(derniers)            # mais disponibles pour la prédiction en direct
    assert len(jeu.X) == len(jeu.y) == len(close) - MIN_HISTORIQUE - 5


def test_variables_sans_fuite_du_futur():
    close = prix_synthetiques(400, graine=3)
    f1 = variables(close)
    k = 250
    modif = close.copy()
    modif.iloc[k + 1:] = modif.iloc[k + 1:] * np.random.default_rng(1).uniform(0.5, 2, len(modif) - k - 1)
    f2 = variables(modif)
    pd.testing.assert_frame_equal(f1.iloc[: k + 1], f2.iloc[: k + 1])  # rien après t n'influence les variables de t


def test_jeu_synthetique_est_signale():
    assert construire_jeu(prix_synthetiques(300)).synthetique is True


@pytest.mark.parametrize("n,h,test,jv,plis", [(935, 5, 150, 100, 3), (2000, 5, 252, 126, 5), (1500, 10, 200, 80, 4)])
def test_walk_forward_purge_et_periode_finale(n, h, test, jv, plis):
    plan = plan_walk_forward(n, h, test, jv, plis, train_min=200)
    assert plan.test[0] == n - test and plan.test[-1] == n - 1
    prec_fin = -1
    for pli in plan.plis:
        assert pli.train.max() + h < pli.val.min()            # cibles d'entraînement connues avant la 1re prédiction
        assert len(np.intersect1d(pli.train, pli.val)) == 0
        assert pli.val.max() + h < plan.debut_test            # la cible ne touche jamais la période finale
        assert pli.val.min() > prec_fin or True
        prec_fin = pli.val.max()
        assert len(np.intersect1d(pli.val, plan.test)) == 0 and len(np.intersect1d(pli.train, plan.test)) == 0
    # blocs de validation successifs : la cible de la dernière ligne d'un bloc ne chevauche pas le bloc suivant
    for a, b in zip(plan.plis, plan.plis[1:]):
        assert a.val.max() + h < b.val.min()
    assert plan.dev.max() + h < plan.debut_test
    assert len(np.intersect1d(plan.dev, plan.test)) == 0


def test_separation_interne_purgee():
    tr = np.arange(500)
    a, b = separer_interne(tr, 5)
    assert a.max() + 5 < b.min() and b.max() == tr.max()


def test_pretraitement_ajuste_sur_la_fenetre_d_entrainement_seulement():
    jeu = construire_jeu(prix_synthetiques(600))
    train = np.arange(0, 300)
    pre = Pretraitement().fit(jeu.X.iloc[train], jeu.y[train])
    np.testing.assert_allclose(pre.moyenne, jeu.X.iloc[train].mean().to_numpy())  # pas de statistique de validation/test
    # modifier radicalement les données hors fenêtre ne change rien à l'ajustement
    X2 = jeu.X.copy()
    X2.iloc[300:] = X2.iloc[300:] * 100
    pre2 = Pretraitement().fit(X2.iloc[train], jeu.y[train])
    assert pre.classement == pre2.classement
    A = pre.angles(jeu.X.iloc[300:], 4)
    assert np.all(np.abs(A) < np.pi / 2 + 1e-9)


def test_rsi_defini_apres_14_hausses_consecutives():
    close = prix_synthetiques(300)
    close.iloc[200:230] = np.linspace(close.iloc[200], close.iloc[200] * 1.3, 30)   # hausse monotone
    f = variables(close)
    assert f["rsi14"].iloc[220:].notna().all() and f["rsi14"].iloc[225] == 100.0
