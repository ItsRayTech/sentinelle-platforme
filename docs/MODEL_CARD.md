# Carte du Modèle : Risque & Fraude

## Version
- **Version du Modèle** : credit_risk:v2 / fraud:v2
- **Date** : 2026-11
- **Statut** : MVP entraîné sur données synthétiques

## Objectif
Évaluer le risque de crédit (probabilité de défaut) et le risque de fraude (probabilité de fraude) pour les transactions financières en temps réel.

## Jeux de Données
*   **Crédit** : 50 000 dossiers synthétiques générés par `ml/training/train_credit_risk.py` (seed 42), taux de défaut 9,2 %.
*   **Fraude** : 80 000 transactions synthétiques générées par `ml/training/train_fraud.py` (seed 42), taux de fraude 3,1 %.
*   **Découpage** : 80 % entraînement / 20 % test, stratifié sur la cible.
*   **Licence** : données synthétiques, aucune donnée réelle de client.

## Variables Utilisées
*   **Client** : `age`, `income_annual` (revenu annuel), `employment_status` (statut emploi), `debt_to_income` (taux endettement), `credit_history_length` (historique crédit), `num_open_accounts` (comptes ouverts), `late_payments_12m` (retards paiement 12m)
*   **Transaction** : `amount` (montant), `merchant_category` (catégorie marchand), `country` (pays), `hour` (heure), `is_new_device` (nouvel appareil), `distance_from_home_km` (distance domicile)
*   **Justification** : Minimisation des données appliquée (pas de noms, adresses ou identifiants directs) pour respecter le RGPD.

## Hypothèses
- Les données d'entraînement sont représentatives des comportements clients 2023-2025.
- Les labels de défaut/fraude sont considérés comme fiables.
- Les variables utilisées sont suffisantes pour estimer le risque sans information identifiante directe.

## Architecture du Modèle
*   **Risque Crédit** : Régression Logistique (`class_weight="balanced"`), déployée. XGBoost (`scale_pos_weight`) en challenger.
*   **Détection Fraude** : HistGradientBoosting supervisé (`class_weight="balanced"`), déployé. Isolation Forest non supervisée en baseline.

## Métriques mesurées (jeu de test)
Le plafond théorique est l'AUC obtenue avec la vraie probabilité utilisée par le générateur : aucun modèle ne peut le dépasser.

| Modèle | AUC | PR-AUC | Plafond (AUC) |
|---|---|---|---|
| Crédit – Régression logistique | 0,762 | 0,311 | 0,762 |
| Crédit – XGBoost | 0,749 | 0,297 | 0,762 |
| Fraude – Gradient Boosting | 0,720 | 0,124 | 0,724 |
| Fraude – Isolation Forest | 0,594 | 0,048 | 0,724 |

*   **Crédit, seuil 0,5** : recall défaut 0,67, précision 0,20. Score de Brier 0,19 (probabilités gonflées par la pondération des classes : à recalibrer avant un usage comme probabilité réelle).
*   **Fraude, seuil d'alerte 0,85** : 1 % des transactions alertées, précision 30 %, recall 10 %. Seuil 0,7 : 4 % d'alertes, recall 21 %.

## Équité & Biais
- Surveillance des métriques par segment d'âge.
- Analyse comparative TPR/FPR par groupe socio-démographique (proxy).
- Rapport d'équité généré à chaque réentraînement.

## Limites
*   Biais potentiel dans les proxys socio-économiques (surveillé via rapports d'équité).
*   Performance dégradée sur les nouveaux types d'appareils (démarrage à froid).

## Scénarios de Défaillance
- Données manquantes ou corrompues.
- Drift important sur nouvelles catégories marchandes.
- Fraude organisée non représentée dans le dataset.

## Conditions d'Utilisation
*   **Système d'Aide à la Décision** : destiné aux flux de travail avec "Humain dans la boucle" (Human-in-the-Loop).
*   **Pas Uniquement Automatisé** : Les décisions à haut risque doivent pouvoir être révisées par un opérateur humain.

## Monitoring
*   Analyse mensuelle de la dérive des features (data drift).
*   Calendrier de réentraînement trimestriel.
