"""Validation chronologique walk-forward avec purge des cibles qui se chevauchent."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Pli:
    nom: str
    train: np.ndarray  # positions (dans le jeu étiqueté)
    val: np.ndarray


@dataclass
class Plan:
    horizon: int
    plis: list[Pli]
    dev: np.ndarray     # entraînement final (tout avant la période finale, purgé)
    test: np.ndarray    # période finale réservée
    debut_test: int
    meta: dict = field(default_factory=dict)


def plan_walk_forward(n: int, horizon: int, jours_test: int, jours_validation: int, n_plis: int,
                      train_min: int = 300, fenetre_max: int | None = None) -> Plan:
    """Construit les plis.

    Position p = séance t ; sa cible est close[p+h]. Règles :
    - entraînement du pli : p + h < début de validation (cible connue AVANT la 1re prédiction) ;
    - validation du pli   : p + h < fin du bloc (la cible ne chevauche pas la période suivante) ;
    - la période finale (derniers `jours_test`) n'intervient dans aucun pli.
    """
    D = n - jours_test  # début de la période finale
    if D <= 0 or n_plis < 1 or jours_validation < horizon + 5:
        raise ValueError("Paramètres de découpage invalides.")
    plis = []
    for k in range(n_plis):
        v0 = D - (n_plis - k) * jours_validation
        v1 = v0 + jours_validation
        tr_fin = v0 - horizon  # exclus : p dont la cible tombe à partir de v0
        tr_deb = 0 if fenetre_max is None else max(0, tr_fin - fenetre_max)
        train = np.arange(tr_deb, tr_fin)
        val = np.arange(v0, v1 - horizon)
        if len(train) < train_min:
            raise ValueError(f"Pli {k + 1} : {len(train)} lignes d'entraînement < minimum {train_min}. "
                             "Réduisez n_plis/jours_validation ou utilisez plus d'historique.")
        plis.append(Pli(f"pli{k + 1}", train, val))
    dev = np.arange(0 if fenetre_max is None else max(0, D - horizon - fenetre_max), D - horizon)
    test = np.arange(D, n)
    return Plan(horizon, plis, dev, test, D, {"jours_test": jours_test, "jours_validation": jours_validation,
                                               "n_plis": n_plis, "train_min": train_min})


def separer_interne(train: np.ndarray, horizon: int, fraction: float = 0.2, minimum: int = 60):
    """Découpe interne (arrêt anticipé + seuil) : la fin de l'entraînement sert de validation interne,
    avec une purge de `horizon` lignes entre les deux."""
    m = max(int(len(train) * fraction), minimum)
    return train[: len(train) - m - horizon], train[len(train) - m:]
