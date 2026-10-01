# Détection de fraude à la carte bancaire : règles métier vs machine learning

## Contexte
Je me place dans le rôle d'un analyste data au sein de l'équipe fraude d'un acteur du paiement par carte (en ligne et en magasin).
L'équipe doit arbitrer en permanence entre deux risques :
- **laisser passer une fraude**, avec une perte financière directe ;
- **bloquer un client légitime**, ce qui crée de la friction, des appels au service client et un risque de perte du client.

Chaque alerte est revue manuellement par un analyste : leur nombre est donc limité par la capacité de l'équipe.

Ce projet s'appuie sur mon expérience d'analyste fraude e-commerce (Fia-Net) et sur ma formation Data Analyst (La Capsule, RNCP niveau 6).

## Objectifs
Construire un système de détection qui, sur une période de test jamais vue par le modèle :
1. intercepte **au moins 80 % du montant fraudé** ;
2. met en alerte **au plus 1 % des transactions** ;
3. atteint une **précision d'au moins 30 %** (au moins 1 vraie fraude pour 3 alertes).

## Démarche
1. Exploration des données orientée métier
2. Création de variables comportementales (vélocité, écart aux habitudes du porteur, distance client-marchand)
3. Baseline à base de **règles métier**, telles qu'utilisées dans une équipe fraude
4. Modèles de **machine learning** (régression logistique, gradient boosting) avec validation temporelle
5. Comparaison règles vs ML vs approche hybride, sur des indicateurs métier et financiers
6. Explicabilité des décisions (SHAP)
7. Application **Streamlit** avec assistant IA qui rédige une justification d'alerte façon analyste

## Données
Dataset Kaggle [Credit Card Transactions Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection) :
environ 1,85 million de transactions sur 2019-2020.
⚠️ Il s'agit de **données simulées** (générateur Sparkov). Les résultats illustrent une méthode, pas les performances d'un système réel.
Les données ne sont pas versionnées dans ce dépôt ; les placer dans `data/raw/`.

## Structure du projet
- `data/` : données brutes et transformées (non versionnées)
- `notebooks/` : analyses pas à pas
- `sql/` : requêtes d'analyse
- `src/` : code réutilisable (préparation, variables, modèles)
- `app/` : application Streamlit
- `reports/` : figures et synthèses

## Installation
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Résultats
_À venir._

## Auteur
Rudy Tripier
