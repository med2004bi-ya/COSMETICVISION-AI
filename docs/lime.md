# Explications LIME à la demande (XAI locale)

Cette couche XAI explique, **uniquement à la demande**, la contribution locale de zones d’un crop de flacon au score Gemini de chacun des **7 critères d’inspection**. Elle ne modifie pas le pipeline d’inspection normal, ne réentraîne aucun modèle et ne déclenche aucun appel Gemini automatique par produit ou par frame.

Les 7 critères sont exposés dans l’API et dans l’interface React (`supported_criteria` et `ui_criteria`) : les six défauts `scratches_cracks`, `deformation`, `cap_closure`, `label_damage`, `stains`, `leakage`, ainsi que le critère de qualité `image_clarity_insufficient`. Les clés canoniques restent celles stockées dans `defect_scores` et envoyées à Gemini pour préserver la compatibilité avec les anciennes inspections. Les alias d’API `label_damage_position` et `visible_leakage` sont normalisés vers `label_damage` et `leakage`.

## Principe

1. Le crop réellement analysé est décodé en RGB.
2. Il est segmenté en superpixels contigus avec SLIC (`scikit-image`, `convert2lab=False`, `enforce_connectivity=True`). Le nombre réel de superpixels peut être inférieur au nombre demandé sur un crop peu texturé.
3. Deux contrôles sont évalués en plus du voisinage :
   - le crop original exact (mêmes octets que l’inspection) ;
   - le crop entièrement masqué (mesure l’effet hors distribution du masquage).
4. Une matrice de masques binaires est échantillonnée avec une graine reproductible. Chaque ligne indique quels superpixels restent visibles. Les superpixels masqués sont remplacés par leur couleur moyenne (`LIME_MASK_MODE=mean`, ou noir/gris si configuré).
5. Chaque image perturbée est encodée en JPEG et envoyée à Gemini via `GeminiImageEvaluator`, qui réutilise le **même modèle**, la **même version d’API**, le **même texte de contexte** et les **mêmes 7 questions** que l’inspection normale (`build_decision_request_kwargs`). Un appel évalue les 7 questions et renvoie un score numérique par critère.
6. Pour chaque critère, une régression locale LIME (échantillonnage pondéré + régression ridge, via `LimeImageExplainer`) relie les masques au score cible.
7. La cible est la probabilité brute `noul` (P(vrai)) du critère, affichée en **points** (`P(vrai) × 100`). Ce n’est jamais l’indice de confiance et ce n’est pas une probabilité calibrée.
8. Les contributions signées par superpixel sont classées, rendues en carte chaude/froide et superposées au crop.

Un seul voisinage LIME est calculé par produit/crop et partagé entre critères : la clé de cache n’inclut pas le critère. Demander un autre critère avec les mêmes paramètres réutilise donc les appels Gemini déjà effectués, tout en produisant une régression locale, des contributions, une heatmap et un overlay propres au critère.

## Explication en langage clair (calculée à la lecture)

Le service `backend/app/services/lime_explanation_service.py` transforme une explication persistée en une restitution déterministe en français, sans modifier les contributions, les scores Gemini ni les images. Il est appelé dans `_explanation_out` du routeur LIME : le champ `plain_language` est donc présent dans les réponses de création de job, de polling et de lecture d’explication, y compris pour les anciennes explications (aucune migration ni régénération n’est nécessaire). Aucun nouvel appel Gemini n’est effectué et le service n’importe aucun client Gemini ou réseau.

Le champ `plain_language` contient :

- `summary` : résumé court en français, qui ne mentionne que les contributions réellement présentes et précise explicitement quand aucune région ne dépasse le seuil de contribution faible ;
- `interpretation` : lecture pas à pas des scores et des contributions, suivie d’un rappel que l’analyse décrit une sensibilité locale aux perturbations et non une localisation certaine de défaut ni une preuve causale ;
- `top_regions` : les régions les plus influentes enrichies d’un effet simple, d’une position approximative déduite du centroïde et des dimensions de l’image (`position non disponible` si les coordonnées manquent ou sont hors bornes) ;
- `fidelity` : niveau de fidélité locale déduit du R² local ;
- `warnings` : points de vigilance structurés (fidélité faible ou indisponible, perturbations ou superpixels insuffisants, stabilité non mesurée, score stocké absent) ;
- `limitations` : limites explicites, notamment l’absence de preuve causale, le caractère non calibré des scores et le fait que les seuils sont des repères propres au projet ;
- `thresholds` : valeurs de seuils effectivement utilisées pour cette lecture.

Seuils **indicatifs propres au projet** (configurables, jamais présentés comme des standards scientifiques universels) :

| Indicateur | Règle | Conséquence dans `plain_language` |
|---|---|---|
| R² local | `< 0,50` | `fidelity.level = "low"`, avertissement `low_local_fidelity` |
| R² local | `0,50 ≤ R² < 0,75` | `fidelity.level = "moderate"` |
| R² local | `≥ 0,75` | `fidelity.level = "good"` |
| R² local absent | — | `fidelity.level = "unavailable"`, avertissement `local_fidelity_unavailable` |
| Perturbations demandées | `< 20` | avertissement `insufficient_perturbations` |
| Perturbations demandées | `20 à 39` | information `below_recommended_perturbations` (recommandé : 40) |
| Superpixels réels | `< 4` | avertissement `insufficient_superpixels` |
| Superpixels réels | `4 à 7` | avertissement `coarse_superpixels` (plage recommandée : 8 à 12) |
| Superpixels réels | `> 12` | information `many_superpixels` |

Le R² local n’est jamais présenté comme une probabilité de confiance ni comme une garantie de correction. Les contributions ne sont jamais converties en affirmation de défaut : une contribution positive signifie que le masquage local fait baisser le score dans le voisinage testé, une contribution négative qu’il le fait monter. Si toutes les contributions sont faibles, le résumé l’indique et n’invente aucune zone influente.

## Refus explicites

LIME est indisponible (et aucun résultat simulé n’est généré) lorsque :

- Gemini est en mode mock ou non configuré (`lime_requires_live_gemini`) ;
- le produit est simulé (`is_mock=true`, `lime_unavailable_simulated_product`) ;
- le produit est en repli sécurisé sans score Gemini réel (`lime_unavailable_fallback`) ;
- le score du critère est absent (`lime_score_unavailable`) ;
- le crop est absent ou illisible (`crop_unavailable`) ;
- le critère est inconnu (`unsupported_criterion`).

## Paramètres et configuration

Variables `backend/.env` (valeurs par défaut) :

| Variable | Défaut | Rôle |
|---|---|---|
| `LIME_DEFAULT_PERTURBATIONS` | `40` | Nombre initial d’images perturbées (prototype : 30–50 dans l’UI ; minimum technique 20, recommandé 40) |
| `LIME_MIN_PERTURBATIONS` / `LIME_MAX_PERTURBATIONS` | `20` / `100` | Bornes serveur |
| `LIME_DEFAULT_SUPERPIXELS` | `8` | Nombre initial de superpixels demandés (plage recommandée 8 à 12) |
| `LIME_MIN_SUPERPIXELS` / `LIME_MAX_SUPERPIXELS` | `4` / `20` | Bornes serveur |
| `LIME_R2_LOW_THRESHOLD` / `LIME_R2_GOOD_THRESHOLD` | `0.50` / `0.75` | Seuils indicatifs du projet pour les niveaux de fidélité locale |
| `LIME_RECOMMENDED_MIN_SUPERPIXELS` / `LIME_RECOMMENDED_MAX_SUPERPIXELS` | `8` / `12` | Plage recommandée de superpixels pour les avertissements |
| `LIME_DEFAULT_SEED` | `42` | Graine par défaut |
| `LIME_WEAK_CONTRIBUTION_THRESHOLD` | `0.01` | Seuil de contribution faible en unités de probabilité (1 point) |
| `LIME_MASK_MODE` | `mean` | Masquage : `mean`, `black` ou `gray` |
| `LIME_JPEG_QUALITY` | `95` | Qualité JPEG des images perturbées |
| `LIME_COMPACTNESS` | `10.0` | Compacité SLIC |
| `LIME_MAX_RETRIES` | `1` | Réessais bornés par image perturbée |
| `LIME_MAX_CONCURRENT_REQUESTS` | `1` | Limite de concurrence Gemini pour LIME |

Le nombre d’appels Gemini est compté réellement : images uniques évaluées, contrôles inclus, réessais et réponses servies par le cache. Avec `K` superpixels réels, le nombre de masques distincts est au plus `2^K` (et au plus `perturbations` + contrôles).

## API

Préfixe : `/api/inspections/{batch_id}/products/{track_id}/lime`

| Méthode | Endpoint | Rôle |
|---|---|---|
| GET | `/` | Disponibilité, 7 critères (`supported_criteria`, `ui_criteria`), scores stockés, explications enregistrées, job actif |
| POST | `/jobs` | Démarre un job (ou renvoie un résultat en cache avec HTTP 200) ; accepte un critère canonique ou un alias |
| GET | `/jobs/{job_id}` | Progression, statut, erreur éventuelle |
| POST | `/jobs/{job_id}/cancel` | Annulation coopérative |
| GET | `/explanations/{criterion}` | Dernière explication persistée pour ce critère |
| GET | `/explanations/{criterion}/images/{kind}` | PNG `original`, `segmentation`, `heatmap` ou `overlay` |

Les résumés renvoyés par `GET /` incluent l’URL de la heatmap propre au critère, la région principale et le statut réel/non live, afin d’alimenter la vue comparative sans partager une même image entre critères.

Un seul job LIME actif à la fois. L’annulation est coopérative : l’appel Gemini en cours se termine, son résultat est conservé dans le cache partiel, puis le job s’arrête sans publier d’explication incomplète. En cas d’erreur (dont HTTP 429 / quota), aucune explication partielle n’est exposée ; relancer avec les mêmes paramètres reprend à partir du cache.

Les artefacts sont écrits sous `STORAGE_DIR/lime/batch_XXXX/track_YYYY/<criterion>/<cache_key>/{original,segmentation,heatmap,overlay}.png`. Les chemins disque ne sont jamais renvoyés ; l’API sert les PNG en `inline` avec `X-Content-Type-Options: nosniff` et `Cache-Control: no-store`.

## Interface React

Le panneau `LimePanel` (dans `frontend/src/components/lime/`) est monté dans l’onglet XAI du produit, après le tableau « Résultats par critère ». Il porte le titre « Comprendre pourquoi ce produit a reçu ce score » et permet de choisir parmi les 7 critères (nom, score Gemini original, statut non généré / en cours / disponible), régler perturbations, superpixels et graine, générer/annuler le calcul du critère sélectionné, suivre la progression et consulter les explications existantes.

Pour une explication disponible, le contenu suit l’ordre suivant :

1. **Résumé en français** (`LimeSummary`) : résumé déterministe, scores, R² local, niveau de fidélité, interprétation, avertissements et limites.
2. **Régions les plus influentes** (`LimeInfluentialRegions`) : cartes des trois régions classées par contribution absolue, avec effet simple, contribution en points et position approximative.
3. **Visualisations LIME** (`LimeVisualizations`) : les quatre images existantes sont conservées — image analysée, découpage en régions (superpixels), carte des influences et influence superposée à l’image — avec titres et descriptions simples, légende visible (orange = augmente le score, bleu = diminue le score, gris = influence faible), agrandissement en lightbox (bouton, clic sur l’image, Échap et flèches) et pastilles numérotées des régions associées aux lignes du tableau. Les couleurs décrivent la contribution locale et n’indiquent ni conformité ni défaut.
4. **Tableau des contributions détaillées** (`LimeContributionsTable`) : toutes les contributions exactes, avec rang, région numérotée, effet local, contribution en points, aire, centroïde et boîte englobante.
5. **Détails techniques repliables** (`LimeTechnicalDetails`) : valeurs exactes et explications accessibles pour les scores, la prédiction locale, le R², les perturbations, les superpixels, la plage de scores, la graine, les paramètres de segmentation, les appels Gemini, la durée, les tokens, la stabilité et les garde-fous.

Le panneau conserve également :

- la vue comparative des 7 critères avec score original, score recalculé, R², région principale, appels Gemini, durée, date, statut et miniature de la heatmap dédiée à chaque critère ;
- les informations de coût (appels Gemini réussis/tentés, réessais, cache, durée, tokens, latences) ;
- les métriques de stabilité lorsqu’elles sont disponibles ;
- les garde-fous et limites.

L’interface rappelle explicitement que les zones influentes ne sont pas une localisation certaine de défaut et que les scores ne sont pas calibrés. La boîte YOLO/ByteTrack reste étiquetée comme localisation du flacon uniquement. Les composants sont organisés par responsabilité dans `frontend/src/components/lime/` (`LimePanel.tsx`, `LimeSummary.tsx`, `LimeInfluentialRegions.tsx`, `LimeVisualizations.tsx`, `LimeTechnicalDetails.tsx`, `lime.types.ts`), et `XaiPanel.tsx` ne fait que monter `LimePanel` après le tableau des critères.

## Évaluation scientifique

Le résumé de chaque explication fournit déjà : sensibilité du score aux perturbations (min/max/moyenne/écart-type, effet du masquage complet, nombre de scores modifiés), nombre d’appels API, réessais, cache, tokens, durée et latences. La stabilité multi-exécutions est évaluée séparément avec un script explicite qui effectue de vrais appels Gemini dans un stockage temporaire isolé (la base et le cache réels ne sont pas modifiés) :

```powershell
cd backend
python scripts\run_lime_experiments.py --batch-id 2 --track-id 1 --dry-run
python scripts\run_lime_experiments.py --batch-id 2 --track-id 1 `
  --seeds 42,43,44 --perturbations 40 --superpixels 10 `
  --confirm-live-calls --output ..\storage\lime_experiments.json
```

Métriques calculées par `app/services/lime_evaluation.py` :

- `mean_abs_contribution_delta_points` / `max_abs_contribution_delta_points` : écart absolu moyen/maximal des contributions (en points) sur les superpixels communs entre paires d’exécutions ;
- `mean_rank_correlation` : corrélation de rang de Spearman moyenne des contributions absolues ;
- `sign_agreement_rate` : taux d’accord de signe/direction ;
- `top_region_match_rate` / `stable_top_region` : stabilité de la région la plus influente ;
- `score_std_points` : dispersion des scores de référence entre exécutions.

La **cohérence avec les défauts visibles** est une vérification humaine : comparer la superposition et les zones classées au crop réel et noter les accords/désaccords. Elle n’est pas automatisée et n’est pas déduite du R² local.

## Limites

- **Non-déterminisme Gemini** : même avec une graine LIME fixe, les réponses de l’API peuvent varier. La stabilité mesurée inclut cette variabilité et ne mesure pas seulement l’échantillonnage LIME.
- **Masquage hors distribution** : remplacer des superpixels par une couleur moyenne/noire crée des images artificielles ; l’effet mesuré est une sensibilité locale à l’occlusion, pas une preuve causale.
- **Régression locale** : un R² local élevé ne garantit pas que le modèle linéaire local capture le comportement de Gemini hors du voisinage échantillonné. Le R² n’est ni une probabilité de confiance ni une garantie de correction.
- **Seuils indicatifs** : les seuils de fidélité (`0,50` / `0,75`), de perturbations (minimum 20, recommandé 40) et de superpixels (minimum 4, recommandé 8 à 12, alerte sous 8) sont des repères propres au projet, pas des standards scientifiques universels.
- **Narration déterministe** : l’explication en langage clair reformule les valeurs persistées ; elle n’ajoute aucune information issue de Gemini et ne remplace pas une validation humaine.
- **Segmentation** : SLIC peut fusionner des zones ou produire moins de superpixels que demandé ; les résultats dépendent de la compacité, de la résolution et du contenu du crop.
- **Coût et quota** : une explication consomme jusqu’à plusieurs dizaines d’appels Gemini ; les erreurs 429/quotas sont propagées sans simulation ni invention de score.
- **Pas de Grad-CAM** : Grad-CAM sur la détection YOLO est étudié pour la phase 2 et expliquerait la détection du flacon, pas les scores Gemini. Il n’est pas implémenté ici et ne doit pas être confondu avec LIME.
