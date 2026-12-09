"""Ligne de commande : python -m vqc_cuivre {rapide|benchmark|predire}"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import HORIZON
from .benchmark import Options, lancer
from .donnees import prix_depuis_csv, prix_synthetiques, prix_yfinance
from .modele import ModeleCuivre


def main(argv=None):
    p = argparse.ArgumentParser(prog="vqc_cuivre", description=__doc__)
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("rapide", help="Vérifie toute la chaîne sur CPU, données SYNTHÉTIQUES (quelques minutes max)")
    r.add_argument("--sortie", type=Path, default=Path("resultats_vqc/rapide"))
    b = sp.add_parser("benchmark", help="Benchmark sur données réelles avec budget de calcul configurable")
    b.add_argument("--source", choices=["yfinance", "csv", "synthetique"], default="yfinance")
    b.add_argument("--csv", type=Path, help="CSV avec colonnes date, close (si --source csv)")
    b.add_argument("--periode", default="10y", help="Historique demandé à yfinance (défaut 10y)")
    b.add_argument("--sortie", type=Path, default=Path("resultats_vqc/benchmark"))
    b.add_argument("--budget-minutes", type=float, default=30.0)
    b.add_argument("--max-configs", type=int, default=40)
    b.add_argument("--max-qubits", type=int, choices=[2, 4, 6], default=6)
    b.add_argument("--graines", type=int, default=3)
    b.add_argument("--epoques", type=int, default=80)
    b.add_argument("--plis", type=int, default=5)
    b.add_argument("--jours-validation", type=int, default=126)
    b.add_argument("--jours-test", type=int, default=252)
    b.add_argument("--train-min", type=int, default=500)
    b.add_argument("--chronos", action="store_true", help="Inclut le modèle actuel (Chronos-2) comme référence")
    b.add_argument("--macro", action="store_true", help="Ajoute dollar, or, pétrole, taux 10 ans, actions, mines (yfinance)")
    b.add_argument("--fred", default="", help="Séries FRED mensuelles avec délai de publication, ex. INDPRO,CPIAUCSL")
    q = sp.add_parser("predire", help="Prédiction pour la dernière clôture avec un modèle sauvegardé")
    q.add_argument("--modele", type=Path, required=True)
    q.add_argument("--source", choices=["yfinance", "csv"], default="yfinance")
    q.add_argument("--csv", type=Path)
    m = sp.add_parser("macro", help="Benchmark A/B/C : quelles données macro améliorent la régression logistique ?")
    m.add_argument("--source", choices=["yfinance", "csv", "synthetique"], default="yfinance")
    m.add_argument("--csv", type=Path, help="CSV date, close (si --source csv) ; dollar/taux restent téléchargés via yfinance")
    m.add_argument("--periode", default="15y")
    m.add_argument("--sortie", type=Path, default=Path("resultats_vqc/hg_macro"))
    m.add_argument("--essai", type=Path, help="dossier de hg_essai : sa dernière date de données fixe la période déjà consultée")
    m.add_argument("--gel-jusqu-au", help="AAAA-MM-JJ : dernière clôture utilisée par hg_essai (sinon lue dans --essai)")
    m.add_argument("--fred-cle", default=None, help="clé API FRED (gratuite) pour les vintages ALFRED d'INDPRO ; sinon variable FRED_API_KEY")
    m.add_argument("--externe", action="append", default=[], metavar="NOM=FICHIER.csv",
                   help="série mensuelle fournie (date_observation,date_publication,valeur) ; répétable")
    m.add_argument("--plis", type=int, default=6)
    m.add_argument("--jours-validation", type=int, default=126)
    m.add_argument("--train-min", type=int, default=500)
    m.add_argument("--confirmation-min", type=int, default=60)
    m.add_argument("--horizon", type=int, default=5, help="horizon de la cible en séances (5 par défaut ; 20 = horizon du suivi quotidien)")
    m.add_argument("--test-final-jours", type=int, default=0,
                   help="réserve les N derniers jours comme test final vu UNE fois (pour un horizon jamais consulté, sans --essai)")
    m.add_argument("--lien", type=float, default=0.0, help="(source synthetique) signal injecté, contrôle positif")
    t = sp.add_parser("tableau", help="Scores par fenêtre, variables utilisées et lecture « circuit ou données ? »")
    t.add_argument("--dossier", type=Path, required=True, help="dossier --sortie d'un benchmark")
    a = p.parse_args(argv)

    if a.cmd == "macro":
        import os, re, sys

        from .macro_bench import (alfred_vintages, dollar_taux_synthetiques, externe_csv, lancer_macro,
                                  telecharger_dollar_taux, vintages_synthetiques)

        gel = a.gel_jusqu_au
        if not gel and a.essai:
            gel = json.loads((a.essai / "modele" / "modele.json").read_text())["meta"]["derniere_date"]
        cle = a.fred_cle or os.environ.get("FRED_API_KEY")
        externes = {}
        for e in a.externe:
            nom, _, chemin = e.partition("=")
            externes[nom.strip()] = externe_csv(Path(chemin))
        if a.source == "synthetique":
            close = prix_synthetiques(3000)
            dt, ind = dollar_taux_synthetiques(close, lien=a.lien), vintages_synthetiques(close)
        else:
            close = prix_yfinance(a.periode) if a.source == "yfinance" else prix_depuis_csv(a.csv)
            dt = telecharger_dollar_taux(a.periode)
            ind = None
            if cle and not re.fullmatch(r"[a-z0-9]{32}", cle):
                print("INDPRO écartée : la clé FRED n'a pas le bon format (32 caractères minuscules/chiffres). "
                      "Remplacez la valeur d'exemple par votre vraie clé.")
            elif cle:
                try:
                    ind = alfred_vintages("INDPRO", cle)
                except Exception as e:  # clé refusée, réseau, quota...
                    print(f"INDPRO écartée : ALFRED a refusé la requête ({e}).")
            else:
                print("INDPRO écartée : pas de clé API FRED (--fred-cle), donc pas de valeurs d'époque vérifiables.")
        res = lancer_macro(close, dt, a.sortie, ind, externes, gel, a.plis, a.jours_validation, a.train_min,
                           a.confirmation_min, commande="python -m vqc_cuivre " + " ".join(argv if argv is not None else sys.argv[1:]),
                           synthetique=a.source == "synthetique", horizon=a.horizon, test_final=a.test_final_jours)
        print((a.sortie / "macro_rapport.md").read_text(encoding="utf-8"))
        return
    if a.cmd == "tableau":
        from .tableau import construire

        print(construire(a.dossier))
        return
    if a.cmd == "rapide":
        res = lancer(prix_synthetiques(1000), Options(mode="rapide", sortie=a.sortie))
    elif a.cmd == "benchmark":
        close = {"yfinance": lambda: prix_yfinance(a.periode), "csv": lambda: prix_depuis_csv(a.csv),
                 "synthetique": lambda: prix_synthetiques(3000)}[a.source]()
        exog, mcfg = None, None
        if a.macro or a.fred:
            from .macro import fred_series, marches_yfinance, variables_exogenes, MARCHES

            codes = [c for c in a.fred.split(",") if c]
            mk = marches_yfinance(a.periode) if a.macro else None
            exog = variables_exogenes(close, mk, fred_series(codes) if codes else None)
            mcfg = {"marches": list(MARCHES) if a.macro else [], "fred": codes}
        res = lancer(close, Options(mode="benchmark", sortie=a.sortie, graines=a.graines, epoques=a.epoques, patience=12,
                                    budget_s=a.budget_minutes * 60, max_configs=a.max_configs, max_qubits=a.max_qubits,
                                    jours_test=a.jours_test, jours_validation=a.jours_validation, n_plis=a.plis,
                                    train_min=a.train_min, inclure_chronos=a.chronos), exog, mcfg)
    else:
        close = prix_yfinance("2y") if a.source == "yfinance" else prix_depuis_csv(a.csv)
        res = ModeleCuivre.charger(a.modele).predire(close)
    print(json.dumps(res, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
