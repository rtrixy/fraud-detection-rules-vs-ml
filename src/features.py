import numpy as np
import pandas as pd

HEURES_NUIT = [22, 23, 0, 1, 2, 3]


def construire_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Construit les variables du modèle à partir des transactions brutes.

    Les variables d'historique n'utilisent que les transactions PASSÉES
    de chaque carte, et jamais l'étiquette is_fraud.
    """
    df = df.sort_values(["cc_num", "trans_date_trans_time"]).reset_index(drop=True).copy()
    t = df["trans_date_trans_time"]

    # 1. Contexte de la transaction
    df["heure"] = t.dt.hour
    df["nuit"] = df["heure"].isin(HEURES_NUIT).astype(int)
    df["jour_semaine"] = t.dt.dayofweek
    df["age"] = ((t - df["dob"]).dt.days / 365.25).astype(int)
    df["log_montant"] = np.log1p(df["amt"])

    # 2. Vélocité : activité de la carte sur la période précédente
    #    closed="left" exclut la transaction en cours de la fenêtre
    par_carte = df.set_index("trans_date_trans_time").groupby("cc_num")["amt"]
    for fenetre in ["1h", "24h", "7D"]:
        roulant = par_carte.rolling(fenetre, closed="left")
        df[f"nb_tx_{fenetre}"] = roulant.count().fillna(0).to_numpy()
        df[f"montant_{fenetre}"] = roulant.sum().fillna(0).to_numpy()

    # 3. Temps écoulé depuis la transaction précédente de la carte (en heures)
    ecart = df.groupby("cc_num")["trans_date_trans_time"].diff().dt.total_seconds() / 3600
    df["heures_depuis_derniere"] = ecart.fillna(24 * 30)

    # 4. Écart aux habitudes : montant comparé à la moyenne passée de la carte
    moyenne_passee = df.groupby("cc_num")["amt"].transform(
        lambda s: s.shift(1).expanding().mean()
    )
    df["montant_moyen_carte"] = moyenne_passee.fillna(df["amt"])
    df["ratio_montant_habitude"] = df["amt"] / df["montant_moyen_carte"]

    # 5. Nouveauté : première transaction de la carte dans cette catégorie
    df["nouvelle_categorie"] = (df.groupby(["cc_num", "category"]).cumcount() == 0).astype(int)

    return df