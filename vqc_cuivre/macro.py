"""Variables macro / inter-marchés OPTIONNELLES, construites sans fuite du futur.

Règles anti-fuite :
- marchés (dollar, or, pétrole, taux 10 ans, actions, mines de cuivre) : toutes les variables sont décalées d'UNE séance
  (on n'utilise que l'information connue à la clôture t-1, car les marchés ne ferment pas à la même heure) ;
- séries FRED mensuelles : la valeur d'un mois n'est utilisable qu'après sa date de publication, approchée par un
  délai FIXE et prudent (observation + délai). Ce ne sont PAS des données « vintage » (ALFRED) : les révisions
  ultérieures ne sont pas modélisées → à signaler dans toute conclusion.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MARCHES = {"dollar": "DX-Y.NYB", "or": "GC=F", "petrole": "CL=F", "taux10": "^TNX", "actions": "^GSPC", "mines": "COPX"}
FRED_DELAIS_JOURS = {"INDPRO": 45, "CPIAUCSL": 45, "UNRATE": 38}  # observation (1er du mois) + délai ≈ publication
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
TOLERANCE_JOURS = 4  # jours fériés / décalages de calendrier


# ---------- téléchargement (réseau requis) ----------
def marches_yfinance(periode: str = "10y", noms: list[str] | None = None) -> pd.DataFrame:
    import yfinance as yf

    cols = {}
    for nom in (noms or list(MARCHES)):
        s = yf.Ticker(MARCHES[nom]).history(period=periode, auto_adjust=False)["Close"].dropna()
        s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
        cols[nom] = s[~s.index.duplicated(keep="last")]
    return pd.DataFrame(cols).sort_index()


def fred_series(codes: list[str]) -> pd.DataFrame:
    df = pd.read_csv(f"{FRED_URL}?id={','.join(codes)}", parse_dates=["observation_date"]).set_index("observation_date")
    return df.apply(pd.to_numeric, errors="coerce").sort_index()


# ---------- variables ----------
def variables_marches(index: pd.DatetimeIndex, close: pd.Series, marches: pd.DataFrame) -> pd.DataFrame:
    m = marches.sort_index().reindex(index, method="ffill", tolerance=pd.Timedelta(days=TOLERANCE_JOURS))
    lm = np.log(m.where(m > 0))
    lc = np.log(close.astype(float)).reindex(index)
    f = pd.DataFrame(index=index)
    for nom in m.columns:
        if nom == "taux10":
            f["taux10_chg5"], f["taux10_chg20"] = m[nom].diff(5), m[nom].diff(20)
        else:
            f[f"{nom}_mom5"], f[f"{nom}_mom20"] = lm[nom] - lm[nom].shift(5), lm[nom] - lm[nom].shift(20)
    for nom in ("or", "petrole"):  # ratios cuivre / autre actif, évolution sur 20 séances
        if nom in lm:
            ratio = lc.shift(1) - lm[nom].shift(1)
            f[f"cuivre_{nom}_mom20"] = ratio - ratio.shift(20)
    return f.shift(1).replace([np.inf, -np.inf], np.nan)  # information connue à t-1 seulement


def variables_fred(index: pd.DatetimeIndex, fred: pd.DataFrame, delais: dict[str, int] | None = None) -> pd.DataFrame:
    delais = {**FRED_DELAIS_JOURS, **(delais or {})}
    sortie = {}
    for code in fred.columns:
        x = fred[code].dropna()
        lx = np.log(x)
        decalage = pd.Timedelta(days=delais.get(code, 45))
        for suffixe, serie in (("yoy", lx - lx.shift(12)), ("chg3", lx - lx.shift(3))):
            s = pd.Series(serie.to_numpy(), index=x.index + decalage).dropna()   # indexée par la DATE DE PUBLICATION
            s = s[~s.index.duplicated(keep="last")].sort_index()
            sortie[f"{code.lower()}_{suffixe}"] = s.reindex(index.union(s.index)).ffill().reindex(index).shift(1)
    return pd.DataFrame(sortie, index=index)


def variables_exogenes(close: pd.Series, marches: pd.DataFrame | None = None, fred: pd.DataFrame | None = None,
                       delais_fred: dict[str, int] | None = None) -> pd.DataFrame:
    parts = []
    if marches is not None:
        parts.append(variables_marches(close.index, close, marches))
    if fred is not None:
        parts.append(variables_fred(close.index, fred, delais_fred))
    if not parts:
        raise ValueError("Aucune source macro fournie.")
    return pd.concat(parts, axis=1)


def exogenes_automatiques(close: pd.Series, config: dict) -> pd.DataFrame:
    """Recrée les variables macro d'un modèle sauvegardé (téléchargement) à partir de sa `macro_config`."""
    marches = marches_yfinance("2y", config.get("marches")) if config.get("marches") else None
    fred = fred_series(config["fred"]) if config.get("fred") else None
    return variables_exogenes(close, marches, fred)


# ---------- données SYNTHÉTIQUES pour tests/démo (ne disent rien sur les vrais marchés) ----------
def marches_synthetiques(close: pd.Series, graine: int = 3, lien: float = 0.0) -> pd.DataFrame:
    """Marchés fictifs. `lien` > 0 injecte, pour un contrôle positif, un lien avec la hausse FUTURE du cuivre à 5 séances."""
    rng = np.random.default_rng(graine)
    n = len(close)
    out = {}
    futur = np.log(close.shift(-5) / close).fillna(0.0).to_numpy()
    for k, nom in enumerate(MARCHES):
        r = 0.006 * rng.standard_normal(n)
        if lien and k == 0:
            r = r + lien * np.sign(futur) * 0.004
        out[nom] = (100.0 if nom != "taux10" else 40.0) * np.exp(np.cumsum(r))
    df = pd.DataFrame(out, index=close.index)
    df.attrs["synthetique"] = True
    return df
