# Fiche des défauts visuels recherchés

> Les descriptions ci-dessous reflètent les questions envoyées par le code à Gemini. Elles ne constituent pas une norme cosmétique et doivent être complétées par des exemples de référence approuvés.

Chaque score est une probabilité estimée par le service pour la condition observée dans le crop. Ce score n’est ni une mesure physique ni une preuve de défaut. Plusieurs défauts peuvent être signalés simultanément.

## 1. Rayures et fissures (`scratches_cracks`)

**Zones examinées :** corps, épaulement, base et bouchon visibles.

**Signal positif :** une ou plusieurs rayures, lignes d’abrasion, fissures ou craquelures visibles.

**Signal négatif :** la surface visible semble lisse et intacte.

**Limites :** rayure masquée, reflet, motif imprimé ou défaut trop petit peut gêner l’évaluation. Faire confirmer par un opérateur en cas de doute.

## 2. Déformation (`deformation`)

**Signal positif :** corps, épaulement, col ou base visiblement plié, cabossé, écrasé, voilé ou hors de sa forme normale.

**Signal négatif :** forme visible régulière, symétrique et non déformée.

**Limites :** la forme normale varie selon le modèle de flacon ; fournir des références produit et vues de référence pour réduire les ambiguïtés.

## 3. Bouchon et fermeture (`cap_closure`)

**Signal positif :** bouchon absent, de travers, incliné, fissuré, cassé, partiellement ouvert ou manifestement mal posé sur le col.

**Signal négatif :** bouchon présent, aligné et correctement posé.

**Limites :** l’image ne mesure pas le couple de serrage ni l’étanchéité. Un aspect visuel correct ne prouve pas la fermeture fonctionnelle.

## 4. Étiquette abîmée ou mal positionnée (`label_damage`)

**Signal positif :** étiquette déchirée, décollée, bullée, froissée, tachée, pliée, de travers, décentrée ou manifestement mal positionnée.

**Signal négatif :** étiquette visible intacte, propre, plate et bien positionnée. Un flacon dont le design ne prévoit pas d’étiquette n’est pas considéré défectueux pour ce seul motif.

**Limites :** le contrôle ne vérifie pas l’exactitude du texte, du lot imprimé ou des mentions réglementaires.

## 5. Taches et salissures (`stains`)

**Signal positif :** tache, salissure, trace, poussière ou résidu de liquide séché visible sur le corps, l’épaulement, la base ou le bouchon.

**Signal négatif :** surface visible apparemment propre, sans tache ni résidu.

**Limites :** reflets, ombres et décorations du flacon peuvent être confondus avec des salissures.

## 6. Fuite visible (`leakage`)

**Signal positif :** produit liquide visible qui suinte ou goutte du bouchon, col, pompe, buse ou corps, ou résidu clairement issu du flacon.

**Signal négatif :** aucun produit qui fuit ni résidu de fuite visible.

**Limites :** l’application recherche des indices visuels uniquement ; elle ne réalise pas un test d’étanchéité et ne peut pas exclure une fuite non visible.

## Contrôle de clarté (pas un défaut produit)

Clé `image_clarity_insufficient`. Le signal est positif si l’image est trop floue, sombre ou surexposée, trop petite, fortement occultée ou coupée au point que l’état du flacon ne peut pas être jugé de façon fiable. Un score élevé conduit à `A_VERIFIER`.

## Consigne de revue

Les défauts au-dessus du seuil de vérification sont rapportés dans le résultat. Un opérateur doit comparer l’image recadrée aux critères approuvés pour le modèle de flacon et enregistrer sa décision selon la procédure qualité du site.
