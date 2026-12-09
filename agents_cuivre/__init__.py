"""Agents LLM (inspirés de TradingAgents) pour le cuivre — EXPÉRIMENTAL, évalué uniquement en temps réel.

Un modèle de langage a déjà « lu » les prix et l'actualité du passé : tester ses prédictions sur des dates passées
mesurerait sa mémoire, pas sa capacité de prévision. Chaque prédiction est donc écrite dans un journal chaîné par hachage
AVANT que la cible à 5 séances soit connue, puis jugée après coup contre la régression logistique.
"""

__version__ = "1.0.0"
HORIZON = 5
