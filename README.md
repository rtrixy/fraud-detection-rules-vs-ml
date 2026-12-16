# Détection de fraude à la carte bancaire : règles métier vs machine learning

> **En bref** : sur 6 mois de transactions jamais vues par le modèle, un gradient boosting intercepte **99 % du montant fraudé** avec **54 % de précision**. La meilleure règle métier, elle, atteint 83 % et 30 %, avec **74 % de fausses alertes en plus** pour une charge de travail équivalente.

**Application** : un tableau de bord Streamlit compare le modèle et la règle sur la période de test. Une file d'alertes, avec les explications SHAP et les notes rédigées par l'assistant IA, est en cours d'ajout.

## Contexte
Je me place dans le rôle d'un analyste data au sein de l'équipe fraude d'un acteur du paiement par carte (en ligne et en magasin).
L'équipe doit arbitrer en permanence entre deux risques :
- **laisser passer une fraude**, avec une perte financière directe ;
- **bloquer un client légitime**, ce qui crée de la friction, des appels au service client et un risque de perte du client.

Chaque alerte est revue manuellement par un analyste : leur nombre est donc limité par la capacité de l'équipe.

Ce projet s'appuie sur mon expérience terrain en fraude e-commerce et paiement (Fia-Net, puis responsable fraude et monétique chez Bazarchic) et sur ma formation Data Analyst & IA (La Capsule).

## Objectifs
Fixés **avant** de modéliser. Il s'agit de construire un système de détection qui, sur une période de test jamais vue :
1. intercepte **au moins 80 % du montant fraudé** ;
2. met en alerte **au plus 1 % des transactions** ;
3. atteint une **précision d'au moins 30 %** (au moins 1 vraie fraude pour 3 alertes).

## Résultats
Période de test : juin à décembre 2020. Le seuil d'alerte a été fixé à l'avance sur une période de validation, comme il le serait en production.

| | Règle métier R1 | Modèle de ML |
|---|---|---|
| Alertes par jour | 23 | **20** |
| Précision | 30,1 % | **53,9 %** |
| Fraudes détectées | 62,6 % | **97,3 %** |
| Montant fraudé intercepté | 83,2 % | **99,0 %** |
| Fausses alertes | 3 116 | **1 789 (−43 %)** |

*R1 = transaction de nuit d'au moins 250 $. C'est la meilleure règle retenue selon le budget d'alertes.*

![Montant fraudé intercepté selon le volume d'alertes](reports/figures/05_rappel_vs_alertes.png)

**Ce que je retiens :**
- **À charge de travail égale, le modèle rate beaucoup moins de fraudes.** La règle R1 se déclenche sur chaque transaction de nuit au-dessus de 250 $, qu'il y ait de la fraude ou non. Ses fausses alertes explosent donc pendant les achats de fin d'année, alors que le modèle reste stable.
- **Un modèle instable, corrigé.** La première version du gradient boosting produisait des scores bloqués à 0 ou à 1. L'ajout d'une régularisation a stabilisé le modèle et nettement amélioré ses performances.
- **L'âge retiré volontairement.** Il n'apportait presque rien (environ 17 fraudes de plus détectées sur 6 mois) mais créait des écarts de fausses alertes entre tranches d'âge. J'ai mesuré ce coût et choisi de l'assumer, pour un modèle plus homogène et plus simple à justifier.

![Contribution des variables au score de risque (SHAP)](reports/figures/06_shap_global.png)

## Démarche
1. **Découverte et qualité des données** : types, doublons, périodes, taux de fraude. Les colonnes d'identité sont écartées.
2. **Exploration orientée métier** : fraude par catégorie de marchand, par montant, par heure.
3. **Variables comportementales** : vélocité sur 1 h, 24 h et 7 jours, écart au montant habituel de la carte, nouvelle catégorie, transaction de nuit. Elles sont calculées **uniquement à partir du passé**, pour éviter toute fuite de données.
4. **Règles métier** : un jeu de règles d'analyste fraude, évalué sous contrainte de budget d'alertes.
5. **Machine learning** : régression logistique puis gradient boosting (`HistGradientBoostingClassifier`), avec une validation temporelle (2019 pour l'apprentissage, début 2020 pour la validation, fin 2020 pour le test).
6. **Explicabilité** : valeurs SHAP au global et transaction par transaction.
7. **Application Streamlit** : un tableau de bord qui compare le modèle et la règle, et une file d'alertes *(en cours d'ajout)*.
8. **Assistant IA** : il rédige une note d'analyste pour chaque alerte (avec Claude Haiku, voir le notebook 08). Le niveau de risque et l'action recommandée sont **calculés à partir du score du modèle, pas décidés par le LLM**. Celui-ci se contente de les expliquer à partir des facteurs aggravants et atténuants.

## Données
Dataset Kaggle [Credit Card Transactions Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection) : environ 1,85 million de transactions sur 2019-2020.

⚠️ Il s'agit de **données simulées** (générateur Sparkov). Les résultats illustrent une méthode, pas les performances d'un système réel.

Les données ne sont pas versionnées dans ce dépôt. Pour relancer les notebooks, placer `fraudTrain.csv` et `fraudTest.csv` dans `data/raw/`.

## Structure du projet
```
├── notebooks/      # analyses pas à pas (01 à 08)
├── src/            # code réutilisable : variables, évaluation, explications SHAP, assistant IA
├── app/            # application Streamlit, ses données agrégées et ses dépendances
├── models/         # modèle entraîné
├── reports/        # figures et tableaux de résultats
└── data/           # données brutes et transformées (non versionnées)
```

## Lancer le projet
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Application (fonctionne sans les données brutes)
streamlit run app/app.py
```
Pour l'assistant IA, créer un fichier `.env` à la racine en suivant `.env.example`.

## Stack
Python · pandas · scikit-learn · SHAP · Streamlit · API Anthropic (Claude)

## Auteur
**Rudy Tripier**, analyste fraude et paiement, en reconversion data.
