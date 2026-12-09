from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(prog="agents_cuivre", description="Agents LLM pour le cuivre (expérimental, évalué en temps réel)")
    sp = p.add_subparsers(dest="cmd", required=True)
    j = sp.add_parser("jour", help="Produit et enregistre la prédiction du jour (une seule fois par date de clôture)")
    j.add_argument("--journal", type=Path, default=Path("journal_agents"))
    j.add_argument("--modele", default="claude-haiku-5-5", help="modèle Anthropic (ANTHROPIC_API_KEY requis)")
    j.add_argument("--flux", action="append", default=None, help="URL de flux RSS (répétable ; défaut : Google Actualités + Mining.com)")
    j.add_argument("--sans-macro", action="store_true")
    e = sp.add_parser("evaluer", help="Évalue le journal contre la régression logistique")
    e.add_argument("--journal", type=Path, default=Path("journal_agents"))
    e.add_argument("--periode", default="5y")
    b = sp.add_parser("essai-sec", help="SIMULATION complète avec faux modèle et fausses actualités (aucun réseau, aucun coût)")
    a = p.parse_args(argv)

    if a.cmd == "jour":
        from vqc_cuivre.donnees import prix_yfinance

        from .agents import LlmAnthropic
        from .jour import lancer_jour
        from .sources import recuperer

        maintenant = datetime.now(timezone.utc)
        close = prix_yfinance("2y")
        items, erreurs = recuperer(maintenant, a.flux)
        macro = None
        if not a.sans_macro:
            try:
                from vqc_cuivre.macro_bench import telecharger_dollar_taux

                m = telecharger_dollar_taux("3mo").ffill()
                m = m[m.index <= close.index[-1]]
                macro = {"dollar": round(float(m.dollar.iloc[-1]), 3), "dollar_20j_%": round(float(m.dollar.pct_change(20).iloc[-1] * 100), 2),
                         "taux10": round(float(m.taux10.iloc[-1]), 3), "taux10_20j": round(float(m.taux10.diff(20).iloc[-1]), 3),
                         "taux3m": round(float(m.taux3m.iloc[-1]), 3)}
            except Exception as ex:
                erreurs.append(f"macro indisponible : {ex}")
        llm = LlmAnthropic(a.modele)
        try:
            ent = lancer_jour(close, llm, a.journal, items, erreurs, macro, maintenant)
        except FileExistsError as ex:           # jour férié / séance déjà enregistrée : rien à faire
            print(f"Rien à faire : {ex}")
            return
        print(json.dumps({k: ent[k] for k in ("id", "statut", "proba_hausse", "confiance", "raisons", "n_actualites", "jetons", "erreur")},
                         ensure_ascii=False, indent=1))
        return
    if a.cmd == "evaluer":
        from vqc_cuivre.donnees import prix_yfinance

        from .evaluation import evaluer_journal, rapport

        print(rapport(evaluer_journal(prix_yfinance(a.periode), a.journal)))
        return
    if a.cmd == "essai-sec":
        from vqc_cuivre.donnees import prix_synthetiques

        from .agents import LlmFactice
        from .evaluation import evaluer_journal, rapport
        from .jour import lancer_jour

        close = prix_synthetiques(1500, graine=2)
        with tempfile.TemporaryDirectory() as d:
            for k in range(70, 0, -1):                                    # 70 dates passées simulées
                c = close.iloc[: len(close) - k]
                lancer_jour(c, LlmFactice(), Path(d), [{"titre": f"Copper news {k}", "source": "simulation", "publie_le": c.index[-1].isoformat() + "+00:00", "lien": ""}],
                            maintenant=datetime.combine(c.index[-1].date(), datetime.min.time(), tzinfo=timezone.utc), simulation=True)
            print(rapport(evaluer_journal(close, d)))
        return


if __name__ == "__main__":
    main(sys.argv[1:])
