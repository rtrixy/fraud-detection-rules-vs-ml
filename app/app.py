import json
from pathlib import Path

import pandas as pd
import streamlit as st

DOSSIER_DATA = Path(__file__).parent / "data"

st.set_page_config(page_title="Console fraude", page_icon="🛡️", layout="wide")


@st.cache_data
def charger_donnees():
    kpis = pd.read_parquet(DOSSIER_DATA / "kpis_journaliers.parquet")
    alertes = pd.read_parquet(DOSSIER_DATA / "alertes.parquet")
    explications = pd.read_parquet(DOSSIER_DATA / "explications.parquet")
    parametres = json.loads((DOSSIER_DATA / "parametres.json").read_text())
    return kpis, alertes, explications, parametres


kpis, alertes, explications, parametres = charger_donnees()

st.title("🛡️ Console d'analyse fraude")
st.caption("Projet portfolio · données simulées (Kaggle, générateur Sparkov) · "
           "période de test : juin à décembre 2020")

onglet_bord, onglet_alertes = st.tabs(["📊 Tableau de bord", "🚨 File d'alertes"])

with onglet_bord:
    total = kpis.sum(numeric_only=True)
    nb_jours = len(kpis)

    def indicateurs(systeme):
        nb_alertes = total[f"alertes_{systeme}"]
        vraies = total[f"vraies_alertes_{systeme}"]
        return {
            "par_jour": nb_alertes / nb_jours,
            "precision": vraies / nb_alertes,
            "rappel_montant": total[f"montant_intercepte_{systeme}"] / total["montant_fraude"],
            "fausses": nb_alertes - vraies,
        }

    m, r = indicateurs("modele"), indicateurs("r1")

    st.subheader("Modèle de ML contre règle métier R1")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Montant fraudé intercepté", f"{m['rappel_montant']:.1%}",
              f"{(m['rappel_montant'] - r['rappel_montant']) * 100:+.1f} pts vs R1")
    c2.metric("Précision des alertes", f"{m['precision']:.1%}",
              f"{(m['precision'] - r['precision']) * 100:+.1f} pts vs R1")
    c3.metric("Alertes par jour", f"{m['par_jour']:.1f}",
              f"{m['par_jour'] - r['par_jour']:+.1f} vs R1", delta_color="inverse")
    c4.metric("Fausses alertes", f"{m['fausses']:,.0f}",
              f"{m['fausses'] / r['fausses'] - 1:+.0%} vs R1", delta_color="inverse")

    st.subheader("Fausses alertes par semaine")
    hebdo = kpis.set_index("date").resample("W").sum()
    hebdo["Modèle de ML"] = hebdo["alertes_modele"] - hebdo["vraies_alertes_modele"]
    hebdo["Règle R1"] = hebdo["alertes_r1"] - hebdo["vraies_alertes_r1"]
    st.line_chart(hebdo[["Modèle de ML", "Règle R1"]])
    st.caption("Une fausse alerte, c'est un client légitime dérangé et du temps d'analyste perdu. "
               "Le seuil du modèle porte sur un score de risque : il s'adapte au niveau de fraude réel. "
               "La règle R1 se déclenche sur chaque transaction de nuit de plus de 250 $, "
               "qu'il y ait de la fraude ou non.")

with onglet_alertes:
    st.info("En construction : ce sera la sous-étape 6.2.")