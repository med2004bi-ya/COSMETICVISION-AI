# Seuils et règles de décision

> Les seuils indiqués sont les valeurs par défaut du code au moment de la génération. Le code les décrit comme des valeurs d’ingénierie initiales, non calibrées scientifiquement. Les seuils effectifs peuvent être configurés dans l’environnement ; consulter les réglages de l’application avant toute interprétation.

## Scores produits

Pour chaque bouteille, Gemini renvoie une probabilité et un niveau de confiance pour six catégories de défaut et une question de clarté. Les probabilités attendues sont comprises entre 0 et 1. Plusieurs défauts peuvent être signalés simultanément.

## Seuils par défaut

| Paramètre | Valeur par défaut | Signification |
|---|---:|---|
| `DEFECT_VERIFIER_THRESHOLD` | 0,35 | À partir de ce score inclus, le défaut est signalé et nécessite au minimum une vérification. |
| `DEFECT_NON_CONFORME_THRESHOLD` | 0,75 | À partir de ce score inclus, le défaut entraîne `NON_CONFORME`, si l’image est exploitable et les réponses complètes. |
| `CLARITY_INSUFFICIENT_THRESHOLD` | 0,50 | À partir de ce score inclus, l’image est jugée insuffisamment claire et le verdict est `A_VERIFIER`. |

Les seuils configurables doivent respecter `DEFECT_VERIFIER_THRESHOLD <= DEFECT_NON_CONFORME_THRESHOLD`.

## Ordre d’application des règles

1. **Réponses absentes ou invalides** : `A_VERIFIER`. L’incertitude ne peut pas produire `CONFORME`.
2. **Clarté insuffisante** : si la probabilité d’image insuffisamment claire atteint le seuil, `A_VERIFIER`. Les signaux de défaut peuvent être conservés, mais ne sont pas confirmés comme verdict de non-conformité.
3. **Non-conformité** : si l’image est exploitable et au moins un score de défaut atteint ou dépasse 0,75 par défaut, `NON_CONFORME`.
4. **Vérification** : si aucun défaut n’atteint 0,75 mais qu’au moins un atteint ou dépasse 0,35, `A_VERIFIER`.
5. **Conformité** : si l’image est exploitable, toutes les réponses requises sont valides et tous les scores de défaut sont strictement inférieurs à 0,35, `CONFORME`.

Une probabilité exactement égale à un seuil suit la règle « supérieur ou égal » correspondante. La décision finale suit cet ordre : par exemple, une clarté insuffisante prend priorité sur un score de défaut élevé.

## Absence de crop ou erreur d’analyse

Si aucune image recadrée acceptable n’existe, si le fichier crop manque, ou si l’appel au service IA échoue, le produit est enregistré `A_VERIFIER`. L’application ne doit pas transformer une erreur technique en conformité.

## Sélection et qualité du crop

Le pipeline conserve les crops acceptables et sélectionne celui au score de qualité le plus élevé (le plus ancien en cas d’égalité). Les critères bloquants par défaut incluent largeur minimale 64 px, hauteur minimale 64 px, netteté Laplacienne minimale 15 et visibilité du flacon d’au moins 98 %. Le score de qualité combine netteté (45 %), taille relative (20 %), visibilité (15 %), éloignement du bord (10 %) et confiance de détection (10 %). Ces valeurs concernent la sélection du crop, pas la classification des défauts.

## Interprétation et gouvernance

Les scores sont des sorties du modèle et ne sont pas des taux de défaut étalonnés sans validation. Avant usage industriel, constituer un jeu d’images annotées, mesurer les faux positifs et faux négatifs par défaut et par modèle de flacon, calibrer les seuils, approuver les critères par le responsable qualité et versionner les paramètres utilisés pour chaque lot.
