// Pure helpers for the on-demand LIME XAI panel.
// No React or DOM dependency: directly testable with Node's test runner.

import type {
  LimeContribution,
  LimeDirection,
  LimeExplanation,
  LimeImageKind,
  LimeJobStatus,
} from '../api/types.ts';

export interface LimeKeyValueRow {
  label: string;
  value: string;
}

export const LIME_CRITERION_ORDER: readonly string[] = [
  'scratches_cracks',
  'deformation',
  'cap_closure',
  'label_damage',
  'stains',
  'leakage',
  'image_clarity_insufficient',
];

export const LIME_CRITERION_LABELS: Record<string, string> = {
  scratches_cracks: 'Rayures et fissures',
  deformation: 'Déformation du flacon',
  cap_closure: 'État du bouchon et fermeture',
  label_damage: "État et position de l'étiquette",
  stains: 'Taches et salissures',
  leakage: 'Fuite visible',
  image_clarity_insufficient: "Qualité et visibilité de l'image",
};

export function limeCriterionLabel(key: string): string {
  return LIME_CRITERION_LABELS[key] ?? key;
}

/** Criteria exposed by the UI, preserving backend order and appending unknowns. */
export function limeUiCriteria(
  backendCriteria: readonly string[] | null | undefined,
): string[] {
  const source =
    backendCriteria && backendCriteria.length > 0
      ? backendCriteria
      : LIME_CRITERION_ORDER;
  const ordered: string[] = [];
  for (const key of [...LIME_CRITERION_ORDER, ...source]) {
    if (source.includes(key) && !ordered.includes(key)) ordered.push(key);
  }
  return ordered;
}

export const LIME_DIRECTION_LABELS: Record<LimeDirection, string> = {
  positive: 'Contribution positive',
  negative: 'Contribution négative',
  weak: 'Contribution faible',
};

export const LIME_DIRECTION_DESCRIPTIONS: Record<LimeDirection, string> = {
  positive:
    'Le masquage de cette zone fait baisser le score : elle soutient le critère dans le voisinage LIME.',
  negative:
    'Le masquage de cette zone fait augmenter le score : elle joue contre le critère dans le voisinage LIME.',
  weak: 'Effet local négligeable, sous le seuil de contribution faible.',
};

export function limeDirectionLabel(direction: LimeDirection): string {
  return LIME_DIRECTION_LABELS[direction] ?? direction;
}

export function limeDirectionDescription(direction: LimeDirection): string {
  return LIME_DIRECTION_DESCRIPTIONS[direction] ?? '';
}

export const LIME_PLAIN_DIRECTION_LABELS: Record<LimeDirection, string> = {
  positive: 'Augmente le score',
  negative: 'Diminue le score',
  weak: 'Influence faible',
};

export function limePlainDirectionLabel(direction: LimeDirection): string {
  return LIME_PLAIN_DIRECTION_LABELS[direction] ?? direction;
}

export function limeSimpleEffectLabel(direction: LimeDirection): string {
  if (direction === 'positive') return 'augmente le score';
  if (direction === 'negative') return 'diminue le score';
  return 'influence faible';
}

export const LIME_IMAGE_LABELS: Record<LimeImageKind, string> = {
  original: 'Image analysée',
  segmentation: 'Découpage en régions (superpixels)',
  heatmap: 'Carte des influences',
  overlay: 'Influence superposée à l’image',
};

export const LIME_IMAGE_DESCRIPTIONS: Record<LimeImageKind, string> = {
  original: 'Crop réellement analysé par Gemini pour ce flacon.',
  segmentation:
    'Découpage SLIC du flacon en régions contiguës utilisées pour construire les images perturbées.',
  heatmap:
    'Chaque région est colorée selon le sens et l’ampleur de sa contribution locale au score : orange pour une augmentation, bleu pour une diminution, gris pour une influence faible.',
  overlay:
    'Régions à contribution non faible superposées au crop original. Les zones d’influence faible restent inchangées.',
};

export const LIME_CAVEAT =
  'Les zones mises en évidence indiquent où le masquage de superpixels modifie localement le score Gemini. Elles ne constituent pas une localisation certaine des défauts ni une preuve causale.';

export const LIME_SCORE_NOTE =
  'Score cible : P(vrai) Gemini brut, affiché en points (P(vrai) × 100). Ce n’est pas une probabilité calibrée.';

export const LIME_REAL_SCORE_NOTE =
  'Explication calculée à partir de vrais appels Gemini en mode live ; aucun score simulé n’est utilisé.';

export const LIME_CACHE_NOTE =
  'Chaque évaluation réussie est mise en cache. En cas d’annulation ou d’erreur (dont HTTP 429), relancer la même explication reprend sans refaire les appels déjà réussis.';

export const LIME_LEGEND: ReadonlyArray<{
  direction: LimeDirection;
  label: string;
  description: string;
}> = [
  {
    direction: 'positive',
    label: 'Orange — augmente le score',
    description:
      'Région dont le masquage fait baisser le score : elle contribue positivement au score dans le voisinage testé.',
  },
  {
    direction: 'negative',
    label: 'Bleu — diminue le score',
    description:
      'Région dont le masquage fait monter le score : elle contribue négativement au score dans le voisinage testé.',
  },
  {
    direction: 'weak',
    label: 'Gris — influence faible',
    description: 'Effet local négligeable, sous le seuil de contribution faible.',
  },
];

export const LIME_FIDELITY_LABELS: Record<string, string> = {
  low: 'Fidélité locale faible',
  moderate: 'Fidélité locale modérée',
  good: 'Bonne fidélité locale',
  unavailable: 'Fidélité locale non disponible',
};

export function limeFidelityLabel(level: string): string {
  return LIME_FIDELITY_LABELS[level] ?? level;
}

export const LIME_METRIC_HELP: Record<string, string> = {
  storedScore:
    'Score P(vrai) enregistré lors de l’inspection Gemini initiale, affiché en points (P(vrai) × 100). Ce n’est pas une probabilité calibrée.',
  referenceScore:
    'Score obtenu en renvoyant à Gemini le crop original non perturbé, avec la même formulation et le même modèle.',
  scoreDelta:
    'Différence entre le score recalculé sur le crop original et le score Gemini enregistré lors de l’inspection.',
  localPrediction:
    'Score prédit par le modèle linéaire local LIME pour l’image non perturbée.',
  localR2:
    'Mesure dans quelle mesure le modèle local LIME reproduit les scores de Gemini sur les images perturbées utilisées. Ce n’est ni une probabilité de confiance ni une garantie de correction.',
  allMasked:
    'Score obtenu quand tous les superpixels sont masqués ; il indique la sensibilité globale du score au masquage.',
  scoreRange:
    'Valeurs minimale et maximale des scores Gemini obtenus sur les images perturbées utilisées.',
  perturbationStats:
    'Moyenne et écart-type des scores obtenus sur les images perturbées.',
  changedCount:
    'Nombre de perturbations dont le score s’écarte du score original au-delà du seuil indiqué.',
  perturbations:
    'Nombre d’images perturbées demandées pour ajuster le modèle local. Repère indicatif du projet : minimum technique 20, valeur recommandée 40.',
  superpixels:
    'Nombre de régions contiguës issues de la segmentation SLIC. Repère indicatif du projet : minimum technique 4, plage recommandée 8 à 12.',
  seed:
    'Graine aléatoire fixant l’échantillonnage des perturbations et la répartition des régions.',
  weakThreshold:
    'En dessous de cette contribution (en points), l’effet d’une région est classé comme faible.',
  maskMode:
    'Couleur utilisée pour masquer un superpixel avant de renvoyer l’image à Gemini.',
  jpegQuality:
    'Qualité d’encodage JPEG des images envoyées à Gemini.',
  compactness:
    'Paramètre de compacité de la segmentation SLIC.',
  apiCalls:
    'Nombre d’appels Gemini réellement effectués et réussis, hors réponses servies par le cache.',
  duration: 'Temps total de génération de l’explication LIME.',
  tokens:
    'Tokens consommés par les appels Gemini, lorsqu’ils sont fournis par l’API.',
  stability:
    'Mesures issues de répétitions réelles avec plusieurs graines. Aucune stabilité n’est estimée sans répétitions effectives.',
  segmentation:
    'Algorithme et paramètres de découpage du crop en régions (superpixels).',
  model:
    'Modèle et mode Gemini utilisés pour évaluer les images perturbées.',
  contribution:
    'Poids local signé d’une région, exprimé en points (P(vrai) × 100). Il décrit le sens de la contribution dans le voisinage testé, pas un défaut.',
  regionRank:
    'Classement des régions par ampleur absolue de leur contribution locale.',
  area:
    'Part de la surface du crop occupée par la région.',
  centroid:
    'Centre géométrique de la région, exprimé en pixels du crop.',
  bbox:
    'Plus petit rectangle englobant la région, exprimé en pixels du crop (x1, y1, x2, y2).',
  position:
    'Position approximative déduite du centroïde dans l’image ; elle ne localise pas un défaut.',
  topRegion:
    'Régions dont la contribution locale est la plus forte en valeur absolue. Une région à influence faible peut apparaître si peu de régions dépassent le seuil.',
};

export interface LimeMarkerPosition {
  leftPercent: number;
  topPercent: number;
}

export function regionMarkerPosition(
  region: Pick<LimeContribution, 'centroid_x' | 'centroid_y'>,
  width: number | null | undefined,
  height: number | null | undefined,
): LimeMarkerPosition | null {
  if (
    width === null ||
    width === undefined ||
    height === null ||
    height === undefined ||
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0
  ) {
    return null;
  }
  const x = region.centroid_x;
  const y = region.centroid_y;
  if (
    !Number.isFinite(x) ||
    !Number.isFinite(y) ||
    x < 0 ||
    y < 0 ||
    x > width ||
    y > height
  ) {
    return null;
  }
  const clampPercent = (value: number) => Math.min(97, Math.max(3, value));
  return {
    leftPercent: clampPercent((x / width) * 100),
    topPercent: clampPercent((y / height) * 100),
  };
}

const LIME_JOB_STATUS_LABELS: Record<LimeJobStatus, string> = {
  queued: 'En attente',
  running: 'En cours',
  completed: 'Terminé',
  failed: 'Échec',
  cancelled: 'Annulé',
};

export function limeJobStatusLabel(status: string): string {
  return LIME_JOB_STATUS_LABELS[status as LimeJobStatus] ?? status;
}

const LIME_PHASE_LABELS: Record<string, string> = {
  queued: 'En attente',
  initializing: 'Initialisation du crop et de la segmentation',
  evaluating: 'Évaluation des images perturbées',
  completed: 'Terminé',
  failed: 'Échec',
  cancelled: 'Annulé',
};

export function limePhaseLabel(phase: string): string {
  return LIME_PHASE_LABELS[phase] ?? phase;
}

const LIME_ERROR_LABELS: Record<string, string> = {
  lime_requires_live_gemini:
    'LIME nécessite un score Gemini réel (mode live). Le mode mock ou non configuré est refusé.',
  lime_unavailable:
    'LIME n’est pas disponible pour ce flacon dans l’état actuel de l’application.',
  lime_unavailable_simulated_product:
    'Ce produit provient d’une inspection simulée : ses scores ne sont pas de vrais scores Gemini.',
  lime_unavailable_fallback:
    'Ce produit est en repli sécurisé sans score Gemini exploitable : LIME ne peut pas être calculé.',
  crop_unavailable: 'Le crop du flacon est indisponible : LIME ne peut pas être calculé.',
  lime_score_unavailable:
    'Aucun score Gemini exploitable n’est enregistré pour ce critère.',
  unsupported_criterion: 'Ce critère n’est pas supporté par l’explication LIME.',
  invalid_lime_parameters: 'Les paramètres LIME demandés sont hors des bornes autorisées.',
  lime_job_conflict: 'Un autre calcul LIME est déjà en cours. Attendez sa fin ou annulez-le.',
  lime_job_not_found: 'Ce calcul LIME est introuvable ou a expiré.',
  quota_exceeded:
    'Quota ou débit Gemini dépassé (HTTP 429). Les évaluations déjà obtenues sont conservées dans le cache : relancez l’explication pour reprendre sans les recalculer.',
  timeout:
    'Le service Gemini n’a pas répondu à temps. Les évaluations déjà obtenues sont conservées dans le cache.',
  network_error:
    'Le service Gemini est injoignable. Les évaluations déjà obtenues sont conservées dans le cache.',
  auth_error: 'Authentification Gemini refusée par l’API.',
  safety_blocked: 'Une réponse Gemini a été bloquée par les filtres de sécurité.',
  invalid_response: 'Réponse Gemini invalide ou incomplète : aucun score n’a été inventé.',
  missing_answer: 'Réponse Gemini incomplète : une question d’inspection n’a pas de réponse.',
  cancelled: 'Explication LIME annulée par l’utilisateur.',
  lime_computation_error: 'Erreur pendant la segmentation ou la régression locale LIME.',
  lime_error: 'Erreur interne pendant le calcul LIME.',
  product_not_found: 'Le produit à expliquer n’existe plus.',
};

export function limeErrorCodeLabel(code: string): string {
  return LIME_ERROR_LABELS[code] ?? `Erreur LIME (${code}).`;
}

export function limeErrorLabel(code: string, message?: string | null): string {
  const known = LIME_ERROR_LABELS[code];
  if (known) return known;
  if (message && message.trim()) return message;
  return limeErrorCodeLabel(code);
}

export function formatMaskMode(mode: string): string {
  if (mode === 'mean') return 'Couleur moyenne du superpixel';
  if (mode === 'black') return 'Noir';
  if (mode === 'gray') return 'Gris';
  return mode;
}

export function limeScoreTargetLabel(target: string): string {
  if (target === 'noul_probability') return 'Probabilité P(vrai) brute (champ noul)';
  return target;
}

export function limeScoreDisplayLabel(display: string): string {
  if (display === 'probability_times_100') return 'Points (P(vrai) × 100)';
  return display;
}

/** Format a score already expressed in points (P(true) × 100), never as %. */
export function formatScorePoints(
  value: number | null | undefined,
  digits = 1,
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return `${value.toLocaleString('fr-FR', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })} pts`;
}

/** Format a signed contribution already expressed in points. */
export function formatContributionPoints(
  value: number | null | undefined,
  digits = 1,
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  const absolute = Math.abs(value).toLocaleString('fr-FR', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
  if (value > 0) return `+${absolute} pts`;
  if (value < 0) return `−${absolute} pts`;
  return `${absolute} pts`;
}

export function formatScoreDelta(
  value: number | null | undefined,
  digits = 1,
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  const absolute = Math.abs(value).toLocaleString('fr-FR', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
  if (value > 0) return `+${absolute} pts`;
  if (value < 0) return `−${absolute} pts`;
  return `${absolute} pts`;
}

/** Format a raw LIME weight in probability units (P(true)), without points. */
export function formatLimeWeight(
  value: number | null | undefined,
  digits = 4,
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return value.toLocaleString('fr-FR', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function formatR2(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return value.toLocaleString('fr-FR', {
    minimumFractionDigits: 3,
    maximumFractionDigits: 3,
  });
}

export function formatLimeDuration(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms) || ms < 0) return '—';
  if (ms < 1000) return `${Math.round(ms).toLocaleString('fr-FR')} ms`;
  const seconds = ms / 1000;
  return `${seconds.toLocaleString('fr-FR', {
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  })} s`;
}

export function formatLimeProgress(
  completed: number,
  total: number,
  percent: number,
): string {
  const safePercent = Number.isFinite(percent)
    ? percent.toLocaleString('fr-FR', { maximumFractionDigits: 1 })
    : '0';
  return `${completed.toLocaleString('fr-FR')} / ${total.toLocaleString('fr-FR')} (${safePercent} %)`;
}

export function formatAreaPercent(ratio: number | null | undefined, digits = 1): string {
  if (ratio === null || ratio === undefined || !Number.isFinite(ratio)) return '—';
  return `${(ratio * 100).toLocaleString('fr-FR', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })} %`;
}

export function formatCentroid(x: number, y: number): string {
  if (!Number.isFinite(x) || !Number.isFinite(y)) return '—';
  return `x ${Math.round(x).toLocaleString('fr-FR')}, y ${Math.round(y).toLocaleString('fr-FR')} px`;
}

export function formatBBox(
  bbox: LimeContribution['bbox'] | null | undefined,
): string {
  if (!bbox) return '—';
  return `x ${bbox.x1}–${bbox.x2}, y ${bbox.y1}–${bbox.y2}`;
}

export function formatTokenCount(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return value.toLocaleString('fr-FR');
}

export function rankedRegions(explanation: LimeExplanation): LimeContribution[] {
  if (explanation.top_regions.length > 0) return explanation.top_regions;
  return [...explanation.contributions]
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
    .slice(0, 3);
}

export function isLiveLimeExplanation(explanation: LimeExplanation): boolean {
  const info = explanation.model_information;
  return info.gemini_mode === 'live' && !info.is_mock && !info.simulated;
}

const STABILITY_LABELS: Record<string, string> = {
  runs: 'Répétitions',
  seeds: 'Graine(s)',
  mean_abs_contribution_delta_points: 'Écart absolu moyen des contributions',
  max_abs_contribution_delta_points: 'Écart absolu maximal des contributions',
  mean_abs_delta_points: 'Écart absolu moyen des contributions',
  max_abs_delta_points: 'Écart absolu maximal des contributions',
  mean_rank_correlation: 'Corrélation de rang moyenne',
  spearman_rank_correlation: 'Corrélation de rang (Spearman)',
  sign_agreement: 'Accord de signe',
  sign_agreement_rate: 'Accord de signe',
  score_std_points: 'Écart-type des scores',
  top_region_stability: 'Stabilité de la région principale',
  stable_top_region: 'Région principale stable',
  top_region_match_rate: 'Taux de correspondance de la région principale',
};

function formatStabilityValue(key: string, value: unknown): string {
  if (typeof value === 'boolean') return value ? 'Oui' : 'Non';
  if (typeof value === 'number' && Number.isFinite(value)) {
    if (key.endsWith('_points')) return formatScorePoints(value, 2);
    if (key.includes('correlation') || key.includes('agreement') || key.includes('rate')) {
      return value.toLocaleString('fr-FR', { maximumFractionDigits: 3 });
    }
    return value.toLocaleString('fr-FR', { maximumFractionDigits: 2 });
  }
  if (typeof value === 'string') return value;
  if (Array.isArray(value)) return value.map((item) => String(item)).join(', ');
  return '—';
}

/** Render known stability metrics; unknown primitive keys are still shown. */
export function stabilityRows(
  stability: Record<string, unknown> | null | undefined,
): LimeKeyValueRow[] {
  if (!stability || typeof stability !== 'object') return [];
  const rows: LimeKeyValueRow[] = [];
  for (const [key, value] of Object.entries(stability)) {
    if (value === null || value === undefined) continue;
    if (typeof value === 'object' && !Array.isArray(value)) continue;
    rows.push({
      label: STABILITY_LABELS[key] ?? key,
      value: formatStabilityValue(key, value),
    });
  }
  return rows;
}

export function imageUnavailableLabel(available: boolean, kind: LimeImageKind): string {
  if (!available) return `Image ${LIME_IMAGE_LABELS[kind].toLowerCase()} indisponible.`;
  return 'Image indisponible (échec du chargement).';
}
