import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from agents_cuivre import agents, evaluation, journal, sources
from agents_cuivre.jour import lancer_jour
from vqc_cuivre.donnees import prix_synthetiques

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)


class Llm:
    modele = "faux"

    def __init__(self, json_ok=True):
        self.json_ok, self.vus, self.jetons = json_ok, [], {"entree": 0, "sortie": 0}

    def __call__(self, systeme, utilisateur):
        self.vus.append((systeme, utilisateur))
        if "Rôle : décideur" in systeme:
            return 'texte ```json {"proba_hausse": 0.99, "confiance": "forte", "raisons": ["a"]} ```' if self.json_ok else "pas de json"
        return "ok"


def item(h, titre="Copper price rises"):
    return {"titre": titre, "source": "x", "publie_le": (NOW + timedelta(hours=h)).isoformat(), "lien": ""}


def test_filtre_exclut_le_futur_et_les_doublons():
    res = sources.filtrer([item(-1), item(-1), item(+1, "Copper later"), item(-24 * 10, "Copper old"), item(-2, "Football")], NOW)
    assert [r["titre"] for r in res] == ["Copper price rises"]


def test_rss_analyse():
    xml = "<rss><channel><item><title>Copper up</title><pubDate>Mon, 16 Nov 2026 10:00:00 GMT</pubDate></item></channel></rss>"
    assert sources.analyser_rss(xml, "s")[0]["publie_le"].startswith("2026-11-16T10:00")


def test_json_borne_et_invalide():
    assert agents.extraire_json('{"proba_hausse": 0.99}')["proba_hausse"] == 0.95
    with pytest.raises(ValueError):
        agents.extraire_json('{"proba_hausse": 1.7}')
    with pytest.raises(ValueError):
        agents.extraire_json("rien")


def test_journal_chaine_et_alteration(tmp_path):
    journal.ajouter(tmp_path, {"id": "a", "x": 1})
    journal.ajouter(tmp_path, {"id": "b", "x": 2})
    journal.verifier(tmp_path)
    with pytest.raises(FileExistsError):
        journal.ajouter(tmp_path, {"id": "a", "x": 3})
    f = tmp_path / "agents_cuivre.jsonl"
    f.write_text(f.read_text().replace('"x": 1', '"x": 9'))
    with pytest.raises(ValueError):
        journal.verifier(tmp_path)


def test_jour_une_seule_fois_et_echec_consigne(tmp_path):
    close = prix_synthetiques(400, graine=1)
    e = lancer_jour(close, Llm(), tmp_path, [item(-1)], maintenant=NOW)
    assert e["statut"] == "ok" and e["proba_hausse"] == 0.95
    with pytest.raises(FileExistsError):
        lancer_jour(close, Llm(), tmp_path, [], maintenant=NOW)
    e2 = lancer_jour(close.iloc[:-1], Llm(json_ok=False), tmp_path, [], maintenant=NOW)
    assert e2["statut"] == "echec" and e2["proba_hausse"] is None
    assert (tmp_path / "entrees" / f"{close.index[-1].date()}.json").exists()


def test_prompts_contiennent_la_date_et_aucune_cible():
    close = prix_synthetiques(400, graine=1)
    llm = Llm()
    lancer_jour(close, llm, "/tmp/_ag_t", [item(-1)], maintenant=NOW) if False else None
    agents.executer(llm, NOW, close, {"rsi": 50.0}, [item(-1)], None)
    tout = "\n".join(s + u for s, u in llm.vus)
    assert "2026-11-20 12:00 UTC" in tout and "connaissance d'événements" in tout


def test_evaluation_provisoire_puis_verdict(tmp_path):
    close = prix_synthetiques(1500, graine=2)
    for k in range(70, 0, -1):
        c = close.iloc[: len(close) - k]
        lancer_jour(c, Llm(), tmp_path, [], maintenant=NOW, simulation=True)
    res = evaluation.evaluer_journal(close, tmp_path)
    assert res["n_evaluables"] >= 60 and res["simulation"] and "Verdict" in evaluation.rapport(res)
    # le LLM sortant toujours 0.95 n'a aucun pouvoir : jamais déclaré meilleur
    assert "dépassent" not in res["verdict"]
    petit = tmp_path.parent / "petit"
    lancer_jour(close.iloc[:-30], Llm(), petit, [], maintenant=NOW)
    assert evaluation.evaluer_journal(close, petit)["verdict"].startswith("Provisoire")


def test_reference_lr_sans_fuite():
    close = prix_synthetiques(1200, graine=3)
    d = close.index[-20]
    a = evaluation.reference_lr(close, [d])
    close2 = close.copy()
    close2.iloc[-19:] = close2.iloc[-19:] * 3          # changer le futur (après d) ne doit rien changer à la prédiction en d
    b = evaluation.reference_lr(close2, [d])
    assert np.isclose(a.p_lr.iloc[0], b.p_lr.iloc[0])
