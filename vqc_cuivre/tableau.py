"""Tableau de lecture d'un dossier de résultats : scores par fenêtre + variables utilisées + « circuit ou données ? »."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lignes = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lignes.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lignes)


def construire(dossier: Path) -> str:
    dossier = Path(dossier)
    if (dossier / "macro_resultats.json").exists():       # dossier produit par `python -m vqc_cuivre macro`
        from .macro_bench import tableau_macro

        return tableau_macro(dossier)
    res = json.loads((dossier / "resultats.json").read_text())
    d = pd.read_csv(dossier / "resultats_par_graine_et_pli.csv")
    modele = json.loads((dossier / "modele" / "modele.json").read_text())
    meta, noms = modele["meta"], modele["pretraitement"]["noms"]
    classement = modele["pretraitement"]["classement"]
    retenue = res["retenue"]
    syn = res["synthetique"]
    L = []
    if syn:
        L.append("> ⚠️ DONNÉES SYNTHÉTIQUES : ce tableau ne dit rien sur le cuivre.\n")

    # 1. Scores par fenêtre (validation walk-forward, moyenne sur les graines)
    vqc = d[(d.famille == "vqc") & (d.modele == retenue)].assign(modele=f"VQC retenu ({retenue})")
    ref = d[d.famille == "reference"]
    t = pd.concat([vqc, ref]).groupby(["modele", "pli"]).balanced_accuracy.mean().unstack("pli")
    t["moyenne"], t["écart-type"] = t.mean(axis=1), t.std(axis=1)
    t = t.sort_values("moyenne", ascending=False).reset_index()
    L.append("## 1. Balanced accuracy par fenêtre de validation\n")
    L.append(_md(t))

    # 2. Variables
    macro = set(meta.get("variables_macro") or [])
    utilisees = list(meta["variables_retenues"])
    L.append("\n## 2. Variables\n")
    L.append(f"- Utilisées par le VQC retenu ({len(utilisees)}) : {', '.join(utilisees)}")
    L.append(f"- Disponibles : {len(noms)} dont {len(macro)} macro/inter-marchés")
    rang = pd.DataFrame({"rang": range(1, len(noms) + 1), "variable": [noms[j] for j in classement]})
    rang["type"] = ["macro" if v in macro else "cuivre seul" for v in rang.variable]
    rang["utilisée par le VQC"] = ["oui" if v in utilisees else "" for v in rang.variable]
    L.append("\nClassement par |corrélation de Spearman| avec la cible, sur la dernière fenêtre d'entraînement :\n")
    L.append(_md(rang.head(12)))

    # 3. Circuit ou données ?
    moy = t.set_index("modele")["moyenne"]
    v = float(moy[f"VQC retenu ({retenue})"])
    classiques = moy.drop([i for i in moy.index if i.startswith("VQC")])
    meilleur_ref, ba_ref = classiques.idxmax(), float(classiques.max())
    abl = {a["variante"]: a for a in res["ablations"]}
    L.append("\n## 3. Circuit ou données ?\n")
    L.append(f"- VQC retenu : {v:.3f} ; meilleure référence classique : `{meilleur_ref}` {ba_ref:.3f} (écart {v - ba_ref:+.3f}).")
    if "sans_intrication" in abl and "circuit_gele" in abl:
        L.append(f"- Ablations : meilleur circuit {abl['meilleur_circuit']['ba_moy']:.3f} | sans intrication "
                 f"{abl['sans_intrication']['ba_moy']:.3f} | circuit gelé {abl['circuit_gele']['ba_moy']:.3f}.")
    L.append(f"- Test final : {res['verdict']}")
    L.append("\nLecture (règles simples, à confirmer sur plusieurs exécutions) :")
    L.append("- Tous les modèles, classiques compris, restent proches de 0,50 → le goulot est la **donnée** (variables, historique).")
    L.append("- Un modèle classique dépasse nettement le VQC → inutile de complexifier le circuit ; améliorer les variables ou "
             "l'ensemble classique.")
    L.append("- Le VQC dépasse les références ET perd avec le circuit gelé / sans intrication, sur plusieurs graines → "
             "seulement là, l'effort **circuit** se justifie.")
    return "\n".join(L) + "\n"
