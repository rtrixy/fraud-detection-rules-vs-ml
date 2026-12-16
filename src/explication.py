import numpy as np
import pandas as pd
import shap

LIBELLES = {
    "amt": "Montant",
    "category": "Catégorie de marchand",
    "heure": "Heure",
    "nuit": "Transaction de nuit (22 h-3 h)",
    "jour_semaine": "Jour de la semaine",
    "city_pop": "Population de la ville du porteur",
    "nb_tx_1h": "Transactions sur 1 h",
    "montant_1h": "Montant dépensé sur 1 h",
    "nb_tx_24h": "Transactions sur 24 h",
    "montant_24h": "Montant dépensé sur 24 h",
    "nb_tx_7D": "Transactions sur 7 jours",
    "montant_7D": "Montant dépensé sur 7 jours",
    "heures_depuis_derniere": "Heures depuis la transaction précédente",
    "montant_moyen_carte": "Panier moyen habituel du porteur",
    "ratio_montant_habitude": "Montant / panier habituel",
    "nouvelle_categorie": "Première transaction dans cette catégorie",
}


class Explicateur:
    """Score et explication SHAP des transactions avec le modèle final."""

    def __init__(self, artefact, transactions_reference):
        self.modele = artefact["modele"]
        self.colonnes = artefact["variables_num"] + artefact["variables_cat"]
        self.type_categorie = pd.CategoricalDtype(artefact["categories"])
        reference = self.vers_numerique(transactions_reference)
        masker = shap.maskers.Independent(reference, max_samples=100)
        self.explainer = shap.PermutationExplainer(self._score_numerique, masker)

    def preparer(self, df):
        X = df[self.colonnes].copy()
        X["category"] = X["category"].astype(self.type_categorie)
        return X

    def vers_numerique(self, df):
        X = self.preparer(df)
        X["category"] = X["category"].cat.codes
        return X.astype(float)

    def _score_numerique(self, X_num):
        X = pd.DataFrame(X_num, columns=self.colonnes)
        X["category"] = pd.Categorical.from_codes(X["category"].astype(int), dtype=self.type_categorie)
        return self.modele.decision_function(X)

    def score(self, df):
        return self.modele.decision_function(self.preparer(df))

    def expliquer(self, df):
        """Contributions SHAP au format long : une ligne par transaction et par variable."""
        valeurs = self.explainer(self.vers_numerique(df), silent=True)
        lisible = self.preparer(df)
        lignes = []
        for i, trans_num in enumerate(df["trans_num"]):
            for j, colonne in enumerate(self.colonnes):
                valeur = lisible.iloc[i, j]
                lignes.append({
                    "trans_num": trans_num,
                    "variable": colonne,
                    "libelle": LIBELLES.get(colonne, colonne),
                    "valeur": valeur if isinstance(valeur, str) else f"{valeur:,.2f}",
                    "contribution": float(valeurs.values[i, j]),
                })
        return pd.DataFrame(lignes)