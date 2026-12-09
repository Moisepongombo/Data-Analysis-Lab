"""Équipe d'agents : technique, actualités, macro → chercheur haussier / baissier → risque → décideur (JSON)."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime

REGLES = (
    "Tu travailles dans une équipe d'analyse du cuivre (contrat HG=F). Date et heure de la décision : {date}. "
    "N'utilise QUE les informations fournies ci-dessous. N'utilise aucune connaissance d'événements ou de prix postérieurs à "
    "cette date, même si tu crois les connaître. Si une information manque, écris « inconnu » au lieu de deviner. "
    "Réponds en français, en moins de 150 mots."
)
ROLES = {
    "technique": "Rôle : analyste technique. Résume la dynamique des prix (tendance, momentum, volatilité) à partir des données chiffrées.",
    "actualites": "Rôle : analyste actualités. Résume ce que les titres récents impliquent pour le cuivre (Chine, stocks, offre, droits de douane). "
                  "Distingue les faits des opinions.",
    "macro": "Rôle : analyste macro. Lis le dollar américain et les taux américains ; dis s'ils pèsent ou non sur le cuivre.",
    "haussier": "Rôle : chercheur haussier. Défends le meilleur argument pour une HAUSSE du cuivre dans les 5 prochaines séances, "
                "en citant les éléments fournis et leurs limites.",
    "baissier": "Rôle : chercheur baissier. Réponds au haussier et défends le meilleur argument pour une BAISSE ou une stagnation "
                "dans les 5 prochaines séances, en citant les éléments fournis et leurs limites.",
    "risque": "Rôle : gestionnaire du risque. Dis quel est le niveau d'incertitude (volatilité, événements à venir, données manquantes) "
              "et s'il faut rester proche de 50 %.",
}
DECIDEUR = (
    "Rôle : décideur. Estime la probabilité que la clôture du cuivre dans 5 séances soit STRICTEMENT supérieure à la clôture "
    "de la dernière séance. Sans information claire, reste proche de 0,50 : la plupart des signaux à 5 séances sont du bruit. "
    'Réponds UNIQUEMENT par un objet JSON : {"proba_hausse": nombre entre 0.05 et 0.95, "confiance": "faible"|"moyenne"|"forte", '
    '"raisons": ["...", "..."]} avec au plus 3 raisons courtes.'
)
VERSION_PROMPTS = hashlib.sha256(json.dumps([REGLES, ROLES, DECIDEUR], sort_keys=True).encode()).hexdigest()[:12]


class LlmAnthropic:
    """Appelle l'API Anthropic (clé dans ANTHROPIC_API_KEY). Compte les jetons pour contrôler le coût."""

    def __init__(self, modele: str = "claude-haiku-5-5", max_tokens: int = 500):
        import anthropic

        self.client, self.modele, self.max_tokens = anthropic.Anthropic(), modele, max_tokens
        self.jetons = {"entree": 0, "sortie": 0}

    def __call__(self, systeme: str, utilisateur: str) -> str:
        r = self.client.messages.create(model=self.modele, max_tokens=self.max_tokens, system=systeme,
                                        messages=[{"role": "user", "content": utilisateur}])
        self.jetons["entree"] += r.usage.input_tokens
        self.jetons["sortie"] += r.usage.output_tokens
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")


class LlmFactice:
    """SIMULATION : aucune prévision réelle. Sert aux tests et à l'essai à blanc."""

    modele = "factice"

    def __init__(self):
        self.jetons = {"entree": 0, "sortie": 0}

    def __call__(self, systeme: str, utilisateur: str) -> str:
        h = int(hashlib.sha256(utilisateur.encode()).hexdigest(), 16) % 1000 / 1000
        if "Rôle : décideur" in systeme:
            return json.dumps({"proba_hausse": round(0.35 + 0.3 * h, 3), "confiance": "faible", "raisons": ["simulation"]})
        return f"[simulation] résumé {h:.3f}"


def extraire_json(texte: str) -> dict:
    """Extrait l'objet JSON d'une réponse (tolère un bloc ```json ou du texte autour) et borne la probabilité."""
    m = re.search(r"\{.*\}", texte, re.S)
    if not m:
        raise ValueError("aucun JSON dans la réponse")
    d = json.loads(m.group(0))
    p = float(d["proba_hausse"])
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"probabilité hors [0,1] : {p}")
    conf = d.get("confiance", "faible")
    return {"proba_hausse": min(max(p, 0.05), 0.95), "confiance": conf if conf in ("faible", "moyenne", "forte") else "faible",
            "raisons": [str(r)[:200] for r in list(d.get("raisons", []))[:3]]}


def texte_technique(close, variables_derniere_ligne: dict) -> str:
    dern = ", ".join(f"{d.date()}: {v:.4f}" for d, v in close.tail(10).items())
    f = ", ".join(f"{k}={v:.4f}" for k, v in variables_derniere_ligne.items())
    return f"Dernières clôtures : {dern}\nIndicateurs (calculés à la dernière clôture) : {f}"


def texte_actualites(items: list[dict]) -> str:
    if not items:
        return "Aucune actualité disponible."
    return "\n".join(f"- [{i['publie_le'][:16]}] {i['titre']} ({i['source']})" for i in items)


def texte_macro(macro: dict | None) -> str:
    return "inconnu (données indisponibles)" if not macro else ", ".join(f"{k}={v}" for k, v in macro.items())


def executer(llm, maintenant: datetime, close, variables_ligne: dict, items: list[dict], macro: dict | None) -> dict:
    """Retourne {resume_agents, decision}. Lève une exception si le décideur ne produit pas un JSON valide (après 1 reprise)."""
    systeme = lambda role: REGLES.format(date=maintenant.strftime("%Y-%m-%d %H:%M UTC")) + "\n" + role
    donnees = {"technique": texte_technique(close, variables_ligne), "actualites": texte_actualites(items), "macro": texte_macro(macro)}
    sortie = {r: llm(systeme(ROLES[r]), donnees[r]) for r in ("technique", "actualites", "macro")}
    synthese = "\n\n".join(f"[{k}] {v}" for k, v in sortie.items())
    sortie["haussier"] = llm(systeme(ROLES["haussier"]), synthese)
    sortie["baissier"] = llm(systeme(ROLES["baissier"]), synthese + f"\n\n[haussier] {sortie['haussier']}")
    debat = synthese + f"\n\n[haussier] {sortie['haussier']}\n\n[baissier] {sortie['baissier']}"
    sortie["risque"] = llm(systeme(ROLES["risque"]), debat)
    final = debat + f"\n\n[risque] {sortie['risque']}"
    derniere = None
    for _ in range(2):
        try:
            return {"resume_agents": {k: v[:1200] for k, v in sortie.items()}, "decision": extraire_json(llm(systeme(DECIDEUR), final))}
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            derniere = e
    raise ValueError(f"décision illisible après reprise : {derniere}")
