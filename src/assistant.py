from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

MODELE_LLM = "claude-haiku-4-5-20251001"

CATEGORIES_FR = {
    "entertainment": "divertissement", "food_dining": "restauration",
    "gas_transport": "carburant et transport", "grocery_net": "alimentation en ligne",
    "grocery_pos": "alimentation en magasin", "health_fitness": "santé et sport",
    "home": "maison", "kids_pets": "enfants et animaux", "misc_net": "divers en ligne",
    "misc_pos": "divers en magasin", "personal_care": "soins personnels",
    "shopping_net": "shopping en ligne", "shopping_pos": "shopping en magasin",
    "travel": "voyage",
}
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MONETAIRES = {"amt", "montant_1h", "montant_24h", "montant_7D", "montant_moyen_carte"}
OUI_NON = {"nuit", "nouvelle_categorie"}

CONSIGNES = """Tu es analyste senior dans l'équipe fraude d'un émetteur de cartes bancaires.
Tu rédiges une note d'analyse courte sur une transaction mise en alerte.

Le niveau de risque et l'action recommandée ont déjà été décidés : reprends-les tels quels,
sans les modifier. Ton rôle est de les expliquer de façon claire et professionnelle.

Structure ta note ainsi :
1. Niveau de risque : reprends celui fourni, en une phrase.
2. Signaux d'alerte : explique les facteurs aggravants en langage métier.
3. Éléments atténuants : explique uniquement les facteurs atténuants fournis.
   S'il n'y en a aucun, écris simplement « Aucun élément atténuant relevé ».
4. Action recommandée : reprends celle fournie, en une phrase de justification.

Règles :
- Appuie-toi uniquement sur les éléments fournis. N'invente aucun fait ni aucune comparaison.
- 120 mots maximum, en français.
- Pas de jargon technique : ne parle ni de modèle, ni de score, ni de poids.
- Tu ne sais pas si la transaction est réellement frauduleuse : ne l'affirme jamais.
- Ne qualifie un élément d'inhabituel, d'anormal ou de suspect que s'il figure dans les facteurs aggravants.
- Ne mets pas de titre général : commence directement par le niveau de risque."""


def niveau_et_action(score):
    """Niveau de risque et action, décidés à partir du score (et non par l'IA).

    Paliers calibrés sur la validation : score ≥ 2 → environ 99 % de fraudes,
    de 0 à 2 → 75 %, sous 0 → environ 12 %.
    """
    if score >= 2:
        return "élevé", "bloquer la carte et contacter le porteur"
    if score >= 0:
        return "modéré", "suspendre la transaction et contacter le porteur pour confirmation"
    return "faible", "laisser passer et surveiller la carte"


def formater_valeur(variable, valeur):
    """Rend une valeur lisible pour un analyste."""
    if variable == "category":
        return CATEGORIES_FR.get(valeur, valeur)
    x = float(str(valeur).replace(",", ""))
    if variable in OUI_NON:
        return "oui" if x >= 0.5 else "non"
    if variable in MONETAIRES:
        return f"{x:,.2f} $"
    if variable == "ratio_montant_habitude":
        return f"{x:.1f} fois le panier habituel"
    if variable == "heures_depuis_derniere":
        return f"{x:.1f} h"
    if variable == "heure":
        return f"{int(x)} h"
    if variable == "jour_semaine":
        return JOURS[int(x)]
    return f"{x:,.0f}"


def _lister(facteurs):
    if facteurs.empty:
        return "- Aucun"
    return "\n".join(f"- {f.libelle} : {formater_valeur(f.variable, f.valeur)}"
                     for f in facteurs.itertuples())


def construire_contexte(alerte, explications, nb_aggravants=5, nb_attenuants=3, seuil_effet=0.3):
    """Résumé factuel d'une alerte, transmis à l'assistant."""
    niveau, action = niveau_et_action(alerte["score"])
    aggravants = (explications[explications["contribution"] > seuil_effet]
                  .sort_values("contribution", ascending=False).head(nb_aggravants))
    attenuants = (explications[explications["contribution"] < -seuil_effet]
                  .sort_values("contribution").head(nb_attenuants))

    return (
        "Transaction :\n"
        f"- Date : {alerte['trans_date_trans_time']:%d/%m/%Y à %H:%M}\n"
        f"- Carte : {alerte['carte']}\n"
        f"- Marchand : {alerte['merchant']} (catégorie : {CATEGORIES_FR.get(alerte['category'], alerte['category'])})\n"
        f"- Montant : {alerte['amt']:,.2f} $\n"
        f"\nNiveau de risque décidé : {niveau}\n"
        f"Action décidée : {action}\n"
        f"\nFacteurs aggravants (du plus au moins important) :\n{_lister(aggravants)}\n"
        f"\nFacteurs atténuants :\n{_lister(attenuants)}"
    )


def rediger_note(contexte, client=None):
    """Demande à Claude de rédiger la note d'analyse."""
    client = client or anthropic.Anthropic()
    reponse = client.messages.create(
        model=MODELE_LLM,
        max_tokens=400,
        system=CONSIGNES,
        messages=[{"role": "user", "content": contexte}],
    )
    return reponse.content[0].text