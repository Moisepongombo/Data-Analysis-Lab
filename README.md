# Data Analysis Lab

Projet d’analyse de données et de prévision de séries temporelles.

## Reproduire les expériences

Python 3.12 est la version utilisée dans le workflow quotidien.

```sh
python -m pip install -r requirements.txt
python nettoyer_donnees.py
python decouper_donnees.py
python entrainer_chronos2.py --steps 100
```

Dans Colab, sélectionnez un GPU et exécutez ces commandes dans des cellules de code avec `%pip` et `!python`. Si PEFT signale un conflit avec le paquet optionnel `torchao`, exécutez `%pip uninstall -y torchao` dans cette session. Après le choix des réglages sur la validation, ajoutez `--evaluer-test` pour calculer la MAE sur les mois réservés au test. Les références sont le dernier niveau connu et, pour INDPRO, le même mois de l'année précédente. Les adaptateurs sont dans `resultats_chronos2/<série>/finetuned-ckpt/`.

## Suivi quotidien

`python suivi.py` écrit un fichier daté dans `journal/` avec les observations effectivement récupérées et les quantiles 10, 50 et 90. Les séries FRED sont INDPRO, PCOPPUSDM et CPIAUCSL (indice des prix américain, en niveau). Le flux RSS de politique monétaire de la Fed fournit le contexte. L'historique FRED peut être révisé et les dates des observations indiquent le mois mesuré. Pour évaluer les prévisions prospectives, comparez les quantiles archivés à la première publication du mois, puis calculez la MAE et la proportion de valeurs entre q10 et q90.

Le suivi utilise Chronos-2 préentraîné par défaut. Pour utiliser l'adaptateur entraîné dans Colab, décompressez-le puis lancez `python suivi.py --adaptateur-indpro /chemin/vers/INDPRO/finetuned-ckpt`. Le workflow GitHub Actions tourne à 13 h 23 UTC (8 h 23 ou 9 h 23 à Toronto) une fois fusionné sur la branche par défaut. Il peut aussi être lancé manuellement depuis Actions. Le journal écrit par ce workflow est public si le dépôt est public.

## Simulation cuivre

Le mercredi, le système compare les quantiles à 20 séances de Chronos-2 au dernier cours quotidien de HG=F et aux frais aller-retour supposés (0,20 %, réglables avec `--frais`). Il archive achat, vente ou aucune position. Le système ne transmet aucun ordre. HG=F est une série de contrats à terme, avec des effets de roulement. Utilisez l'historique du contrat réellement négocié pour étudier les exécutions réelles.

`python backtest_cuivre.py` rejoue la règle sur cinq années de données quotidiennes. Les décisions du mercredi utilisent les clôtures antérieures, les entrées simulées ont lieu à la clôture du mercredi, et les positions ne se chevauchent pas. Le CSV et le terminal donnent les résultats après frais. La baisse maximale est calculée sur les positions clôturées. Les archives quotidiennes commenceront au premier lancement réussi du workflow.

## VQC cuivre (expérimental, optionnel)

Classifieur quantique variationnel (PennyLane, **simulateur CPU**) qui prédit `close[t+5] > close[t]`.
Il ne remplace rien : le suivi quotidien, le modèle Chronos-2 et l'interface restent inchangés par défaut.

```bash
pip install -r requirements-vqc.txt
python -m pytest tests -q                                   # tests (anti-fuite, purge, VQC, rechargement, e2e)
python -m vqc_cuivre rapide                                 # vérifie la chaîne, CPU, données SYNTHÉTIQUES
python -m vqc_cuivre benchmark --source yfinance --budget-minutes 60 --max-qubits 4 --graines 3 \
       --sortie resultats_vqc/hg --chronos                  # benchmark réel (réseau requis ; --chronos = modèle actuel)
python -m vqc_cuivre predire --modele resultats_vqc/hg/modele --source yfinance
python suivi.py --vqc resultats_vqc/hg/modele               # ajoute `vqc_cuivre` au journal (sinon inchangé)
```

La période finale est évaluée **une seule fois** (`test_final.lock`) ; pour refaire une expérience, changez `--sortie`.
Le score n'est affiché comme probabilité que si la calibration est vérifiée (sinon : « score »).
Un meilleur résultat sur simulateur n'est pas une preuve d'avantage quantique.

### Variables macro (optionnel)

```bash
python -m vqc_cuivre benchmark --source yfinance --periode 15y --macro --fred INDPRO,CPIAUCSL \
  --budget-minutes 60 --graines 3 --chronos --sortie resultats_vqc/hg_macro
```
- `--macro` : dollar, or, pétrole, taux 10 ans, actions, mines de cuivre (yfinance), décalés d'**une séance** (aucune information de la séance courante).
- `--fred` : séries mensuelles utilisables seulement après un **délai de publication fixe** (45 j par défaut). Ce ne sont pas des données « vintage » : les révisions ne sont pas modélisées.
- Toutes les références (régression logistique, arbres, VQC) reçoivent exactement les mêmes variables.
- Un modèle sauvegardé avec macro recrée ses variables au moment de `predire` / `suivi.py --vqc` (réseau requis).

### Benchmark macro A/B/C (régression logistique)

```bash
export FRED_API_KEY=...   # clé gratuite https://fredaccount.stlouisfed.org/apikeys (vintages ALFRED d'INDPRO)
python -m vqc_cuivre macro --source yfinance --periode 15y --essai resultats_vqc/hg_essai \
       --plis 6 --jours-validation 126 --sortie resultats_vqc/hg_macro
python -m vqc_cuivre tableau --dossier resultats_vqc/hg_macro
```
- A = clôtures du cuivre seules (variables de `hg_essai`) ; B = A + dollar + taux US ; C = B + séries mensuelles **à disponibilité historique vérifiable** (INDPRO en vintages ALFRED ; CSV via `--externe NOM=fichier.csv` avec `date_observation,date_publication,valeur`). Les autres séries (PMI chinois, stocks de cuivre) sont écartées et le rapport dit pourquoi.
- Mêmes dates et mêmes fenêtres pour A, B, C ; deux placebos (dollar décalé au hasard) mesurent le risque de faux positif.
- La période ultérieure à `hg_essai` est évaluée une seule fois (`confirmation.lock`) dès qu'elle compte ≥ 60 observations à cible connue ; avant cela, les gains sont provisoires.
- Contrôle de la règle sur données synthétiques (12 tirages sans signal : 0 faux positif ; 12 tirages avec signal planté : 12 détections) — cela ne prouve rien sur le cuivre réel.

#### Test à 20 séances (horizon du suivi quotidien), sans toucher à `hg_essai`
```bash
python -m vqc_cuivre macro --source yfinance --periode 15y --horizon 20 --test-final-jours 252 \
  --plis 6 --jours-validation 126 --sortie resultats_vqc/hg_macro_h20
```
Les 252 derniers jours sont réservés et évalués **une seule fois** ; utilisez un seul passage (avec la clé FRED si vous voulez INDPRO).

## Agents LLM (expérimental, évalué uniquement en temps réel)

Équipe d'agents (technique, actualités, macro → haussier / baissier → risque → décideur) inspirée de TradingAgents.
**Ne modifie ni le modèle actuel ni l'interface.** Chaque jour, une prédiction est écrite dans `journal_agents/agents_cuivre.jsonl`
(chaîné par hachage, une seule fois par date de clôture), puis jugée après 5 séances contre la régression logistique.

    pip install -r requirements-agents.txt
    export ANTHROPIC_API_KEY=...            # clé personnelle
    python -m agents_cuivre essai-sec       # simulation sans réseau ni coût (aucune valeur prédictive)
    python -m agents_cuivre jour            # à lancer 1×/jour après la clôture du COMEX
    python -m agents_cuivre evaluer         # rapport ; verdict provisoire tant que < 60 prédictions à cible connue

Cron (lun-ven 23 h) : `0 23 * * 1-5 cd /chemin/data-analysis-lab && . .venv/bin/activate && python -m agents_cuivre jour >> agents.log 2>&1`

Limites : un LLM connaît le passé → aucun backtest sur dates passées n'est valide ; seules les prédictions horodatées avant le résultat comptent.
Les probabilités ne sont pas présentées comme calibrées tant que la règle de calibration n'est pas satisfaite.
