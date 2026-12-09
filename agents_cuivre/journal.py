"""Journal append-only chaîné par hachage : une ligne par date de clôture, jamais réécrite."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _hash(prev: str, corps: dict) -> str:
    return hashlib.sha256((prev + json.dumps(corps, sort_keys=True, ensure_ascii=False)).encode()).hexdigest()


def lire(dossier: Path) -> list[dict]:
    f = Path(dossier) / "agents_cuivre.jsonl"
    if not f.exists():
        return []
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]


def verifier(dossier: Path) -> None:
    prev = "0" * 64
    for i, e in enumerate(lire(dossier), 1):
        corps = {k: v for k, v in e.items() if k != "hash"}
        if e.get("prev_hash") != prev or _hash(prev, corps) != e.get("hash"):
            raise ValueError(f"Journal altéré à la ligne {i} (date {e.get('id')}).")
        prev = e["hash"]


def ajouter(dossier: Path, entree: dict) -> dict:
    """Ajoute une entrée. Refuse si la date existe déjà (empêche de relancer jusqu'à obtenir une réponse favorable)."""
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    verifier(dossier)
    existantes = lire(dossier)
    if any(e["id"] == entree["id"] for e in existantes):
        raise FileExistsError(f"La prédiction du {entree['id']} est déjà enregistrée et ne peut pas être refaite.")
    prev = existantes[-1]["hash"] if existantes else "0" * 64
    e = {**entree, "prev_hash": prev}
    e["hash"] = _hash(prev, e)
    with open(dossier / "agents_cuivre.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n")
    return e
