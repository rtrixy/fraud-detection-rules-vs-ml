import anthropic
from dotenv import load_dotenv

load_dotenv()

MODELE_LLM = "claude-haiku-4-5-20251001"

CONSIGNES = """Tu es analyste senior dans l'équipe fraude d'un émetteur de cartes bancaires.
Tu rédiges une note d'analyse courte sur une transaction mise en alerte par le modèle de scoring.

Règles :
- Appuie-toi uniquement sur les éléments fournis. N'invente aucun fait.
- Structure ta note ainsi :
  1. Niveau de risque (élevé, modéré ou faible), en une phrase.
  2. Les signaux qui ont déclenché l'alerte, traduits en langage métier.
  3. Les éléments rassurants, s'il y en a.
  4. L'action recommandée, parmi : bloquer la carte et contacter le porteur ; contacter le porteur pour confirmation ; laisser passer sous surveillance.
- 120 mots maximum, en français, ton professionnel.
- Pas de jargon technique : ne parle ni de SHAP, ni de modèle, ni de contributions chiffrées.
- Tu ne sais pas si la transaction est réellement frauduleuse : ne l'affirme jamais."""


def construire_contexte(alerte, explications, seuil, nb_facteurs=6):
    """Résumé factuel d'une alerte, transmis à l'assistant."""
    principaux = explications.reindex(
        explications["contribution"].abs().sort_values(ascending=False).index
    ).head(nb_facteurs)

    facteurs = [
        f"- {f.libelle} : {f.valeur} → {'augmente' if f.contribution > 0 else 'diminue'} le risque "
        f"(poids {f.contribution:+.1f})"
        for f in principaux.itertuples()
    ]
    return (
        "Transaction :\n"
        f"- Date : {alerte['trans_date_trans_time']:%d/%m/%Y à %H:%M}\n"
        f"- Carte : {alerte['carte']}\n"
        f"- Marchand : {alerte['merchant']} (catégorie {alerte['category']})\n"
        f"- Montant : {alerte['amt']:.2f} $\n"
        f"\nScore de risque : {alerte['score']:.1f} (seuil d'alerte : {seuil:.1f} ; "
        "plus le score est élevé, plus le risque est fort)\n"
        "\nPrincipaux facteurs relevés :\n" + "\n".join(facteurs)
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