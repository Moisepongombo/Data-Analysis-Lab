"""Classifieur à circuit quantique variationnel (PennyLane, simulateur default.qubit).

Encodage : RY(angle) par qubit. Circuit : rotations entraînables Rot (+ intrication optionnelle),
éventuellement ré-encodage des variables à chaque couche (data re-uploading).
Sortie : valeurs attendues <Z_i> → tête logistique (poids a, biais b) → score en (0, 1).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

INTRICATIONS = ("aucune", "anneau_cnot", "chaine_cz", "complete_cz")
INITS = ("normale", "uniforme", "petite")


@dataclass(frozen=True)
class ConfigVQC:
    n_qubits: int = 2
    n_couches: int = 1
    reupload: bool = False
    intrication: str = "anneau_cnot"
    gele: bool = False          # circuit gelé : seuls la tête (a, b) est entraînée
    init: str = "normale"
    lr: float = 0.08
    epoques: int = 60
    patience: int = 10
    l2: float = 1e-3

    def __post_init__(self):
        if self.intrication not in INTRICATIONS or self.init not in INITS:
            raise ValueError("Configuration VQC invalide")

    @property
    def n_params_circuit(self) -> int:
        return self.n_couches * self.n_qubits * 3

    @property
    def n_params(self) -> int:
        return self.n_params_circuit + self.n_qubits + 1

    @property
    def n_params_entrainables(self) -> int:
        return self.n_qubits + 1 if self.gele else self.n_params

    def nom(self) -> str:
        return (f"{self.n_qubits}q-{self.n_couches}c-{'reup' if self.reupload else 'simple'}-"
                f"{self.intrication}{'-gele' if self.gele else ''}-{self.init}")

    def vers_dict(self) -> dict:
        return asdict(self)


def _intriquer(nq: int, mode: str) -> None:
    if nq < 2 or mode == "aucune":
        return
    if mode == "anneau_cnot":
        paires = [(0, 1)] if nq == 2 else [(i, (i + 1) % nq) for i in range(nq)]
        for a, b in paires:
            qml.CNOT(wires=[a, b])
    elif mode == "chaine_cz":
        for i in range(nq - 1):
            qml.CZ(wires=[i, i + 1])
    elif mode == "complete_cz":
        for i in range(nq):
            for j in range(i + 1, nq):
                qml.CZ(wires=[i, j])


@lru_cache(maxsize=64)
def _circuit(nq: int, couches: int, reupload: bool, intrication: str):
    dev = qml.device("default.qubit", wires=nq)

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circ(x, w):
        for l in range(couches):
            if l == 0 or reupload:
                for i in range(nq):
                    qml.RY(x[..., i], wires=i)
            for i in range(nq):
                qml.Rot(w[l, i, 0], w[l, i, 1], w[l, i, 2], wires=i)
            _intriquer(nq, intrication)
        return [qml.expval(qml.PauliZ(i)) for i in range(nq)]

    return circ


def _sigmoide(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class VQC:
    def __init__(self, config: ConfigVQC, graine: int = 0):
        self.config, self.graine = config, graine
        self.w = self.a = self.b = None
        self.historique: dict = {}

    # ---- circuit ----
    def _sorties(self, A, w):
        c = self.config
        out = _circuit(c.n_qubits, c.n_couches, c.reupload, c.intrication)(A, w)
        return pnp.stack(out, axis=-1)

    def _init(self):
        c, rng = self.config, np.random.default_rng(self.graine)
        shape = (c.n_couches, c.n_qubits, 3)
        if c.init == "normale":
            w = rng.normal(0, 0.5, shape)
        elif c.init == "uniforme":
            w = rng.uniform(-np.pi, np.pi, shape)
        else:
            w = rng.normal(0, 0.05, shape)
        return w, rng.normal(0, 0.3, c.n_qubits), 0.0

    # ---- entraînement ----
    def fit(self, A, y, Av, yv) -> "VQC":
        c = self.config
        A, y, Av, yv = (np.asarray(v, float) for v in (A, y, Av, yv))
        w0, a0, b0 = self._init()
        sw = np.where(y == 1, len(y) / (2 * max(y.sum(), 1)), len(y) / (2 * max((1 - y).sum(), 1)))  # classes équilibrées
        n_c = c.n_params_circuit
        t0 = time.perf_counter()

        if c.gele:  # sorties du circuit figé calculées une fois
            Z, Zv = np.asarray(self._sorties(A, w0)), np.asarray(self._sorties(Av, w0))
            w_fixe = w0
            theta = np.concatenate([a0, [b0]])

            def logits(th, which):
                return (Z if which == "tr" else Zv) @ th[:-1] + th[-1]
            def cout(th):
                z = Z @ th[:-1] + th[-1]
                return pnp.mean(sw * (pnp.logaddexp(0, z) - y * z)) + c.l2 * pnp.sum(th[:-1] ** 2)
        else:
            theta = np.concatenate([w0.ravel(), a0, [b0]])
            shape = w0.shape

            def desempaqueter(th):
                return th[:n_c].reshape(shape), th[n_c:-1], th[-1]
            def cout(th):
                w, a, b = desempaqueter(th)
                z = self._sorties(A, w) @ a + b
                return pnp.mean(sw * (pnp.logaddexp(0, z) - y * z)) + c.l2 * pnp.sum(a ** 2)
            def logits(th, which):
                w, a, b = desempaqueter(np.asarray(th))
                return np.asarray(self._sorties(Av, w)) @ a + b

        grad = qml.grad(cout)
        m, v = np.zeros_like(theta), np.zeros_like(theta)
        meilleur, best_th, attente, hist = np.inf, theta.copy(), 0, []
        ep = 0
        for ep in range(1, c.epoques + 1):
            g = np.asarray(grad(pnp.array(theta, requires_grad=True)))
            m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
            theta = theta - c.lr * (m / (1 - 0.9 ** ep)) / (np.sqrt(v / (1 - 0.999 ** ep)) + 1e-8)
            zv = logits(theta, "val")
            lv = float(np.mean(np.logaddexp(0, zv) - yv * zv))  # log loss de validation interne
            hist.append(lv)
            if lv < meilleur - 1e-4:
                meilleur, best_th, attente = lv, theta.copy(), 0
            else:
                attente += 1
                if attente >= c.patience:
                    break
        theta = best_th
        if c.gele:
            self.w, self.a, self.b = w_fixe, theta[:-1], float(theta[-1])
        else:
            self.w, self.a, self.b = theta[:n_c].reshape(w0.shape), theta[n_c:-1], float(theta[-1])
        self.historique = {"epoques_effectives": ep, "meilleure_log_loss_val": float(meilleur),
                           "temps_entrainement_s": time.perf_counter() - t0}
        return self

    # ---- prédiction ----
    def decision(self, A) -> np.ndarray:
        Z = np.asarray(self._sorties(np.asarray(A, float), self.w))
        return Z @ self.a + self.b

    def predict_proba(self, A) -> np.ndarray:
        return _sigmoide(self.decision(A))

    def latence_ms(self, A, repetitions: int = 25) -> float:
        une = np.asarray(A, float)[:1]
        self.predict_proba(une)
        t = []
        for _ in range(repetitions):
            t0 = time.perf_counter()
            self.predict_proba(une)
            t.append((time.perf_counter() - t0) * 1000)
        return float(np.median(t))

    # ---- persistance ----
    def sauvegarder(self, dossier: Path) -> None:
        dossier = Path(dossier)
        dossier.mkdir(parents=True, exist_ok=True)
        np.savez(dossier / "poids_vqc.npz", w=self.w, a=self.a, b=np.array(self.b))
        (dossier / "config_vqc.json").write_text(json.dumps({"config": self.config.vers_dict(), "graine": self.graine,
                                                              "historique": self.historique}, indent=2))

    @classmethod
    def charger(cls, dossier: Path) -> "VQC":
        dossier = Path(dossier)
        meta = json.loads((dossier / "config_vqc.json").read_text())
        z = np.load(dossier / "poids_vqc.npz")
        m = cls(ConfigVQC(**meta["config"]), meta["graine"])
        m.w, m.a, m.b = z["w"], z["a"], float(z["b"])
        m.historique = meta.get("historique", {})
        return m
