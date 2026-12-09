"""Prétraitement et sélection de variables, ajustés UNIQUEMENT sur la fenêtre d'entraînement."""
from __future__ import annotations

import numpy as np
import pandas as pd


class Pretraitement:
    def __init__(self) -> None:
        self.noms: list[str] = []
        self.moyenne = self.ecart = None
        self.classement: list[int] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Pretraitement":
        A = X.to_numpy(float)
        self.noms = list(X.columns)
        self.moyenne = A.mean(0)
        self.ecart = A.std(0)
        self.ecart[self.ecart < 1e-12] = 1.0
        Z = np.clip((A - self.moyenne) / self.ecart, -4, 4)
        # Classement par |corrélation de Spearman| avec la cible, puis filtre de redondance (|ρ| < 0,85)
        rang = pd.DataFrame(Z).rank()
        yr = pd.Series(y).rank()
        force = np.abs(rang.corrwith(yr).fillna(0.0).to_numpy())
        corr = rang.corr().fillna(0.0).abs().to_numpy()
        choisis: list[int] = []
        for j in np.argsort(-force):
            if all(corr[j, i] < 0.85 for i in choisis):
                choisis.append(int(j))
        choisis += [int(j) for j in np.argsort(-force) if int(j) not in choisis]
        self.classement = choisis
        return self

    def standardiser(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        A = X.to_numpy(float) if hasattr(X, "to_numpy") else np.asarray(X, float)
        return np.clip((A - self.moyenne) / self.ecart, -4, 4)

    def selection(self, k: int) -> list[int]:
        return self.classement[:k]

    def angles(self, X, k: int) -> np.ndarray:
        """k variables retenues, encodées en angles dans (−π/2, π/2) (monotone, sans repli)."""
        Z = self.standardiser(X)[:, self.selection(k)]
        return (np.pi / 2) * np.tanh(Z / 2)

    def noms_selection(self, k: int) -> list[str]:
        return [self.noms[j] for j in self.selection(k)]

    def vers_dict(self) -> dict:
        return {"noms": self.noms, "moyenne": self.moyenne.tolist(), "ecart": self.ecart.tolist(),
                "classement": self.classement}

    @classmethod
    def depuis_dict(cls, d: dict) -> "Pretraitement":
        p = cls()
        p.noms, p.classement = d["noms"], d["classement"]
        p.moyenne, p.ecart = np.array(d["moyenne"]), np.array(d["ecart"])
        return p
