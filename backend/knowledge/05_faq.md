# FAQ CosmeticVision AI

## Que fait l’application ?

Elle traite une vidéo de flacons sur convoyeur, suit les bouteilles détectées, choisit une image recadrée et évalue des défauts visuels avec Gemini. Elle enregistre un verdict et les informations de traçabilité disponibles.

## YOLO détecte-t-il les défauts ?

Non. Dans ce projet, YOLOv8n localise les bouteilles et ByteTrack les suit. L’évaluation des six défauts visuels est demandée à Gemini sur le crop sélectionné.

## Quels défauts sont recherchés ?

Rayures/fissures, déformation, bouchon/fermeture, dommage ou mauvais positionnement d’étiquette, taches/salissures et fuite visible. Une question distincte évalue si l’image est trop peu claire pour juger.

## Que signifie `CONFORME` ?

Avec les valeurs par défaut, cela signifie que les réponses sont complètes et valides, l’image a passé le contrôle de clarté et tous les scores de défaut sont inférieurs à 0,35. Cela ne remplace pas une validation qualité réglementée.

## Pourquoi un produit est-il `A_VERIFIER` ?

Notamment parce que le crop est absent/inacceptable, l’image est insuffisamment claire, un score de défaut atteint le seuil de vérification sans atteindre le seuil de non-conformité, ou l’analyse a échoué/retourné des réponses incomplètes.

## Que signifie `NON_CONFORME` ?

Avec les valeurs par défaut, au moins un score de défaut atteint 0,75 ou plus, les réponses sont valides et le contrôle de clarté n’a pas bloqué la décision. Vérifier le défaut et le critère qualité applicable au produit.

## Les seuils sont-ils des normes certifiées ?

Non. Le code les décrit comme des valeurs d’ingénierie initiales non calibrées scientifiquement. Ils doivent être évalués sur des données représentatives et approuvés par l’équipe qualité.

## Que signifie le score de probabilité ?

C’est le score probabiliste renvoyé par le modèle pour une question visuelle. Il ne constitue pas une mesure physique ni une garantie statistique de conformité.

## Pourquoi une bouteille n’a-t-elle pas de crop ?

Aucun crop candidat n’a satisfait les contrôles d’acceptation, par exemple dimensions minimales, netteté ou visibilité. Le produit est alors envoyé en vérification manuelle.

## Le résultat peut-il être simulé ?

Oui. Avec `GEMINI_MOCK_MODE=true`, le service renvoie des résultats simulés sans appeler Gemini. Le lot et les produits portent l’indicateur `is_mock`. Les résultats simulés ne sont pas des prédictions réelles.

## L’application prouve-t-elle qu’un flacon ne fuit pas ?

Non. Elle cherche uniquement des indices visuels de fuite dans l’image. Une fuite non visible ou un défaut fonctionnel requiert un test adapté.

## Peut-on analyser la composition ou lire les mentions réglementaires ?

Ce n’est pas une capacité documentée par le pipeline actuel. L’inspection porte sur les défauts visuels listés ; la conformité du texte d’étiquette n’est pas évaluée.

## Que faire si le lot échoue ?

Consulter le statut et le message d’erreur, vérifier le format et l’intégrité de la vidéo, ainsi que la disponibilité du worker et de la configuration IA, puis relancer selon la procédure du site. Ne pas traiter un lot `FAILED` comme un contrôle terminé.

## Où consulter les résultats ?

Dans la page du lot et de ses produits, ou via `GET /api/inspections/{batch_id}/results`. Les lots terminés proposent aussi des rapports CSV/JSON et une vidéo annotée si celle-ci a été générée.
