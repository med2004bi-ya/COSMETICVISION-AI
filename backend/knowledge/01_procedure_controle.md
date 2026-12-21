# Procédure de contrôle visuel des flacons

> Document de travail généré depuis le code de CosmeticVision AI. Les critères métier doivent être validés par le responsable qualité avant utilisation industrielle.

## 1. Objet et périmètre

Cette procédure décrit le contrôle visuel automatisé de flacons cosmétiques en plastique filmés sur un convoyeur. Le système détecte et suit les bouteilles avec YOLOv8n et ByteTrack, sélectionne une image recadrée de qualité suffisante, puis demande à Gemini d’évaluer six catégories de défauts. YOLO localise les bouteilles : il ne détecte pas les défauts.

Le contrôle porte uniquement sur les défauts visibles dans l’image. Il ne vérifie pas la composition du produit, son contenu chimique, son poids, son étanchéité réelle sous pression, sa conformité réglementaire ni les défauts invisibles.

## 2. Préparation

1. Vérifier que la caméra filme les bouteilles de façon suffisamment nette, éclairée et dégagée.
2. Vérifier que les flacons passent individuellement ou restent suffisamment séparés pour que le suivi vidéo puisse les distinguer.
3. Utiliser un format vidéo accepté par l’application : MP4, AVI, MOV, MKV ou WEBM selon la configuration.
4. Enregistrer le lot et conserver son identifiant retourné par l’application.

## 3. Déroulement dans l’application

1. Importer la vidéo depuis la page de dépôt.
2. L’application enregistre le lot et place l’analyse en arrière-plan. Le statut évolue de `PENDING` à `PROCESSING`, puis à `COMPLETED` ou `FAILED`.
3. YOLOv8n détecte les bouteilles (classe COCO bouteille) et ByteTrack suit chaque bouteille dans la vidéo.
4. Le pipeline évalue les crops candidats. Un crop est admissible s’il respecte les dimensions minimales, le seuil de netteté et la visibilité minimale configurés.
5. Le meilleur crop admissible est sélectionné pour chaque piste. S’il n’y en a aucun, le produit est classé `A_VERIFIER` sans appel à Gemini.
6. Gemini évalue les six défauts et l’insuffisance de clarté sur le crop retenu. En mode simulé, les résultats sont marqués comme simulés et ne constituent pas une inspection réelle.
7. Le moteur de décision applique les seuils configurés et enregistre le verdict, les scores et les motifs.
8. Consulter les résultats du lot, puis examiner manuellement tous les produits `A_VERIFIER` et les non-conformités selon la procédure qualité de l’établissement.

## 4. Règles de traitement

- Les pistes sont finalisées lorsqu’une bouteille traverse la zone d’inspection, lorsqu’elle n’est plus détectée pendant le nombre configuré de frames, ou à la fin de la vidéo.
- Une bouteille suivie correspond à un produit du lot, identifié par le couple identifiant du lot et identifiant de piste.
- Une image manquante, une réponse IA en erreur ou des scores incomplets ne doivent jamais être transformés en `CONFORME`.
- Le résultat automatisé est une aide au tri. La validation industrielle des critères, des seuils et des actions correctives appartient au responsable qualité.

## 5. Enregistrements à conserver

Conserver l’identifiant du lot, le statut, le nom de la vidéo, les compteurs du lot, le verdict de chaque produit, les scores par défaut, le mode réel ou simulé, la référence temporelle du crop, les informations de qualité disponibles et le rapport exporté si nécessaire. Respecter la politique interne de conservation des vidéos et images.

## 6. Points à valider par le site

Avant mise en production, documenter l’éclairage et le positionnement caméra requis, les variantes de flacons autorisées, les critères de rejet propres au produit, les règles d’échantillonnage et de contre-contrôle, la gestion des faux positifs/négatifs et la personne autorisée à libérer un lot.
