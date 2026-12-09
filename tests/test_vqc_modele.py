import json
import numpy as np
import pennylane as qml
import pytest

from vqc_cuivre.metriques import bootstrap_diff_ba, calibration, choisir_seuil, ece, evaluer
from vqc_cuivre.references import NIVEAUX, probas_chronos, proba_hausse_depuis_quantiles
from vqc_cuivre.vqc import VQC, ConfigVQC, _circuit


def jouet(n=300, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.uniform(-1.2, 1.2, (n, 2))
    return A, (A[:, 0] > 0).astype(float)


def test_sorties_pauli_z_et_scores_dans_les_bornes():
    cfg = ConfigVQC(n_qubits=4, n_couches=2, reupload=True, epoques=3)
    A = np.random.default_rng(0).uniform(-1, 1, (50, 4))
    m = VQC(cfg, 0)
    m.w, m.a, m.b = *m._init()[:1], np.ones(4) * 0.5, 0.0
    z = np.asarray(m._sorties(A, m.w))
    assert z.shape == (50, 4) and np.all(np.abs(z) <= 1 + 1e-9)       # <Z> ∈ [−1, 1]
    p = m.predict_proba(A)
    assert np.all((p > 0) & (p < 1))


def test_gradient_fini_et_non_nul():
    cfg = ConfigVQC(n_qubits=3, n_couches=2)
    A = np.random.default_rng(1).uniform(-1, 1, (20, 3))
    from pennylane import numpy as pnp
    w = pnp.array(np.random.default_rng(2).normal(0, .5, (2, 3, 3)), requires_grad=True)
    g = qml.grad(lambda w: pnp.mean(pnp.stack(_circuit(3, 2, False, "anneau_cnot")(A, w), axis=-1) ** 2))(w)
    assert np.all(np.isfinite(g)) and np.abs(g).sum() > 0


def test_apprend_une_tache_simple():
    A, y = jouet()
    Av, yv = jouet(100, 1)
    m = VQC(ConfigVQC(epoques=60), 0).fit(A, y, Av, yv)
    assert ((m.predict_proba(Av) > 0.5) == yv).mean() > 0.9
    assert m.historique["epoques_effectives"] <= 60


def test_circuit_gele_ne_modifie_pas_les_poids_du_circuit():
    A, y = jouet(); Av, yv = jouet(100, 1)
    cfg = ConfigVQC(gele=True, epoques=15)
    m = VQC(cfg, 3).fit(A, y, Av, yv)
    w0 = VQC(cfg, 3)._init()[0]
    np.testing.assert_array_equal(m.w, w0)
    assert cfg.n_params_entrainables == cfg.n_qubits + 1 < cfg.n_params


def test_sans_intrication_n_a_aucune_porte_a_deux_qubits():
    x, w = np.zeros((2, 3)), np.zeros((1, 3, 3))
    avec = qml.specs(_circuit(3, 1, False, "anneau_cnot"))(x, w)["resources"].gate_types
    sans = qml.specs(_circuit(3, 1, False, "aucune"))(x, w)["resources"].gate_types
    assert avec.get("CNOT", 0) == 3 and "CNOT" not in sans and "CZ" not in sans
    assert qml.specs(_circuit(3, 1, False, "complete_cz"))(x, w)["resources"].gate_types["CZ"] == 3


def test_reupload_repete_l_encodage_a_chaque_couche():
    x, w = np.zeros((2, 3)), np.zeros((3, 3, 3))
    assert qml.specs(_circuit(3, 3, True, "aucune"))(x, w)["resources"].gate_types["RY"] == 9
    assert qml.specs(_circuit(3, 3, False, "aucune"))(x, w)["resources"].gate_types["RY"] == 3


def test_graine_reproductible_et_sauvegarde_rechargement(tmp_path):
    A, y = jouet(); Av, yv = jouet(100, 1)
    cfg = ConfigVQC(n_qubits=2, n_couches=2, reupload=True, epoques=10)
    m1, m2 = VQC(cfg, 5).fit(A, y, Av, yv), VQC(cfg, 5).fit(A, y, Av, yv)
    np.testing.assert_allclose(m1.predict_proba(Av), m2.predict_proba(Av), atol=1e-12)
    m1.sauvegarder(tmp_path)
    m3 = VQC.charger(tmp_path)
    np.testing.assert_allclose(m1.predict_proba(Av), m3.predict_proba(Av), atol=1e-12)  # même prédiction après rechargement
    assert m3.config == cfg and cfg.n_params == 2 * 2 * 3 + 3


def test_metriques_et_seuil():
    y = np.array([0, 0, 1, 1])
    assert evaluer(y, [0.1, 0.4, 0.6, 0.9], 0.5)["balanced_accuracy"] == 1.0
    assert evaluer(y, [0.6, 0.6, 0.6, 0.6], 0.5)["balanced_accuracy"] == 0.5
    s = choisir_seuil(y, [0.1, 0.4, 0.6, 0.9])
    assert 0.35 <= s <= 0.65 and s == 0.5          # ex æquo départagés vers 0,5
    assert choisir_seuil([1, 1, 1], [0.3, 0.5, 0.7]) == 0.5


def test_calibration_refuse_un_score_non_calibre():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    mauvais = np.clip(0.5 + 0.4 * (y * 0 + rng.normal(0, 1, 500)), 0.01, 0.99)
    assert calibration(y, mauvais, y.mean())["probabilite_calibree"] is False
    bon = np.clip(0.5 + 0.0 * y, 0.01, 0.99)
    assert calibration(y[:100], bon[:100], 0.5)["probabilite_calibree"] is False   # n < 300
    assert ece(y, np.full(500, y.mean())) < 0.05
    lo, hi = bootstrap_diff_ba(y, bon, 0.5, bon, 0.5)
    assert lo <= 0 <= hi


def test_conversion_quantiles_chronos_en_probabilite():
    q = np.linspace(95, 105, 9)
    assert proba_hausse_depuis_quantiles(q, 94.0) == 0.95 and abs(proba_hausse_depuis_quantiles(q, 106.0) - 0.05) < 1e-9
    assert abs(proba_hausse_depuis_quantiles(q, 100.0) - 0.5) < 1e-9
    assert proba_hausse_depuis_quantiles(q, 99.0) > proba_hausse_depuis_quantiles(q, 101.0)


def test_probas_chronos_avec_pipeline_factice():
    import pandas as pd

    class Fake:
        def predict_quantiles(self, series, prediction_length, quantile_levels):
            assert prediction_length == 5 and quantile_levels == NIVEAUX
            return [np.array([[np.linspace(s[-1] - 1, s[-1] + 1, 9)] * 5]).reshape(1, 5, 9) for s in series], None

    close = pd.Series(np.linspace(100, 110, 300), index=pd.bdate_range("2025-01-01", periods=300))
    p = probas_chronos(Fake(), close, close.index[200:210], 5)
    assert p.shape == (10,) and np.allclose(p, 0.5, atol=1e-6)
