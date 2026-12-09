"""Actualités du cuivre : flux RSS, filtrées pour n'inclure que ce qui était publié AVANT l'heure de la décision."""
from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.request import Request, urlopen

FLUX_PAR_DEFAUT = [
    "https://news.google.com/rss/search?q=copper+price+OR+copper+market+OR+copper+demand&hl=en-US&gl=US&ceid=US:en",
    "https://www.mining.com/feed/",
]
MOTS_CLES = re.compile(r"copper|cuivre|comex|lme|chile|codelco|freeport|china demand|tariff", re.I)


def _utc(txt: str) -> datetime | None:
    try:
        d = parsedate_to_datetime(txt)
    except (TypeError, ValueError):
        return None
    return d.astimezone(timezone.utc) if d.tzinfo else d.replace(tzinfo=timezone.utc)


def analyser_rss(xml_texte: str, source: str) -> list[dict]:
    racine = ET.fromstring(xml_texte)
    items = []
    for it in racine.iter("item"):
        date = _utc((it.findtext("pubDate") or "").strip())
        titre = (it.findtext("title") or "").strip()
        if date and titre:
            items.append({"titre": titre, "source": source, "publie_le": date.isoformat(), "lien": (it.findtext("link") or "").strip()})
    return items


def telecharger(url: str, delai: int = 30) -> list[dict]:
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 (suivi-cuivre)"})
    with urlopen(req, timeout=delai) as r:
        return analyser_rss(r.read().decode("utf-8", errors="replace"), re.sub(r"^https?://([^/]+)/.*$", r"\1", url))


def filtrer(items: list[dict], maintenant: datetime, jours: int = 7, max_items: int = 40) -> list[dict]:
    """Garde les actualités des `jours` derniers jours PUBLIÉES AVANT `maintenant` (jamais de futur), dédupliquées."""
    maintenant = maintenant.astimezone(timezone.utc)
    debut = maintenant - timedelta(days=jours)
    vus, sortie = set(), []
    for it in sorted(items, key=lambda x: x["publie_le"], reverse=True):
        d = datetime.fromisoformat(it["publie_le"])
        cle = re.sub(r"\W+", " ", it["titre"].lower())[:80]
        if not (debut <= d <= maintenant) or cle in vus or not MOTS_CLES.search(it["titre"]):
            continue
        vus.add(cle)
        sortie.append(it)
    return sortie[:max_items]


def recuperer(maintenant: datetime, flux: list[str] | None = None, **kw) -> tuple[list[dict], list[str]]:
    items, erreurs = [], []
    for url in flux or FLUX_PAR_DEFAUT:
        try:
            items += telecharger(url)
        except Exception as e:  # un flux en panne ne doit pas arrêter la journée
            erreurs.append(f"{url} : {type(e).__name__}: {e}")
    return filtrer(items, maintenant, **kw), erreurs


def empreinte(items: list[dict]) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
