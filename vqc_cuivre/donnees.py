"""Données, variables (passé uniquement) et cible close[t+5] > close[t]."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import HORIZON

MIN_HISTORIQUE = 60  # séances nécessaires pour calculer toutes les variables
NOMS_VARIABLES = [
    "r1", "r2", "r3", "mom5", "mom10", "mom20", "mom60", "vol10", "vol20", "vol_ratio",
    "ecart_ma20", "ecart_ma50", "rsi14", "z60",
]


# ---------- sources de prix ----------
def prix_synthetiques(n: int = 1600, graine: int = 7, fin: str = "2026-11-20", memoire: float = 0.04) -> pd.Series:
    """Série SYNTHÉTIQUE (marche aléatoire à volatilité variable).

    `memoire` = autocorrélation AR(1) des rendements : 0,04 (quasi imprévisible, défaut) ; ~0,25 pour un
    « contrôle positif » (signal injecté) qui vérifie que la chaîne sait détecter un vrai signal.
    Sert uniquement à vérifier la chaîne de traitement. Elle ne dit RIEN sur le cuivre.
    """
    rng = np.random.default_rng(graine)
    vol = np.empty(n)
    vol[0] = 0.015
    eps = rng.standard_normal(n)
    r = np.zeros(n)
    for t in range(1, n):
        vol[t] = np.sqrt(1e-6 + 0.08 * r[t - 1] ** 2 + 0.9 * vol[t - 1] ** 2)
        r[t] = memoire * r[t - 1] + vol[t] * eps[t]
    dates = pd.bdate_range(end=fin, periods=n)
    s = pd.Series(3.5 * np.exp(np.cumsum(r)), index=dates, name="Close")
    s.attrs["synthetique"] = True
    return s


def prix_depuis_csv(chemin: Path) -> pd.Series:
    df = pd.read_csv(chemin)
    cols = {c.lower(): c for c in df.columns}
    dcol = cols.get("date") or cols.get("observation_date") or df.columns[0]
    ccol = cols.get("close") or cols.get("cloture") or cols.get("clôture") or df.columns[1]
    s = pd.Series(pd.to_numeric(df[ccol], errors="coerce").to_numpy(), index=pd.to_datetime(df[dcol]), name="Close")
    s = s.dropna().sort_index()
    if not s.index.is_unique:
        raise ValueError("Dates dupliquées dans le CSV de prix.")
    s.attrs["synthetique"] = False
    return s


def prix_yfinance(periode: str = "10y") -> pd.Series:
    import yfinance as yf

    s = yf.Ticker("HG=F").history(period=periode, auto_adjust=False)["Close"].dropna()
    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
    # Exclut la séance du jour (clôture éventuellement provisoire), comme suivi.prix_cuivre().
    s = s[s.index.date < pd.Timestamp.now(tz="America/New_York").date()]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.attrs["synthetique"] = False
    return s


# ---------- variables : uniquement des informations disponibles à la clôture t ----------
def variables(close: pd.Series, exog: pd.DataFrame | None = None) -> pd.DataFrame:
    c = close.astype(float)
    lc = np.log(c)
    r = lc.diff()
    f = pd.DataFrame(index=c.index)
    f["r1"], f["r2"], f["r3"] = r, r.shift(1), r.shift(2)
    for k in (5, 10, 20, 60):
        f[f"mom{k}"] = lc - lc.shift(k)
    f["vol10"], f["vol20"] = r.rolling(10).std(), r.rolling(20).std()
    f["vol_ratio"] = r.rolling(5).std() / f["vol20"]
    f["ecart_ma20"] = lc - np.log(c.rolling(20).mean())
    f["ecart_ma50"] = lc - np.log(c.rolling(50).mean())
    d = c.diff()
    gain, perte = d.clip(lower=0).rolling(14).mean(), (-d.clip(upper=0)).rolling(14).mean()
    rsi = 100 - 100 / (1 + gain / perte.replace(0, np.nan))
    rsi = rsi.mask((perte == 0) & (gain > 0), 100.0).mask((perte == 0) & (gain == 0), 50.0)  # définition standard
    f["rsi14"] = rsi.where(gain.notna() & perte.notna())
    f["z60"] = (c - c.rolling(60).mean()) / c.rolling(60).std()
    f = f[NOMS_VARIABLES]
    if exog is not None:  # variables macro déjà construites sans fuite (voir macro.py)
        f = f.join(exog.reindex(f.index))
    return f.replace([np.inf, -np.inf], np.nan)


@dataclass
class Jeu:
    """Lignes à cible connue (X, y) + dernières lignes sans cible (prédiction en direct)."""
    close: pd.Series
    X: pd.DataFrame      # lignes dont la cible est connue
    y: np.ndarray        # 0/1
    live: pd.DataFrame   # lignes dont close[t+h] est encore inconnu (exclues de l'entraînement)
    horizon: int
    synthetique: bool
    exog_cols: tuple = ()

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.X.index


def construire_jeu(close: pd.Series, horizon: int = HORIZON, exog: pd.DataFrame | None = None) -> Jeu:
    close = close.sort_index()
    if not close.index.is_unique:
        raise ValueError("Index de dates dupliqué.")
    X = variables(close, exog).iloc[MIN_HISTORIQUE:]
    futur = close.shift(-horizon)
    connue = futur.reindex(X.index).notna()
    y = (futur > close).astype(float).reindex(X.index)
    Xc, yc = X[connue], y[connue]
    if exog is not None:  # les variables macro commencent parfois plus tard : on coupe le début, jamais le milieu
        debut = Xc.dropna().index[0]
        Xc, yc = Xc.loc[debut:], yc.loc[debut:]
    if Xc.isna().any(axis=None):
        manq = Xc.isna()
        detail = "; ".join(f"{c} : {int(manq[c].sum())} lignes (du {manq[c][manq[c]].index[0].date()} au "
                           f"{manq[c][manq[c]].index[-1].date()})" for c in Xc.columns[manq.any()])
        raise ValueError(f"Variables manquantes au milieu de la période — {detail}")
    return Jeu(close=close, X=Xc, y=yc.to_numpy(), live=X[~connue].dropna(), horizon=horizon,
               synthetique=bool(close.attrs.get("synthetique", False)), exog_cols=tuple(exog.columns) if exog is not None else ())
