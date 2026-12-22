import { test } from 'node:test';
import assert from 'node:assert/strict';
import type { LimeContribution, LimeExplanation } from '../src/api/types.ts';
import {
  LIME_CRITERION_LABELS,
  LIME_CRITERION_ORDER,
  LIME_FIDELITY_LABELS,
  LIME_IMAGE_DESCRIPTIONS,
  LIME_IMAGE_LABELS,
  LIME_LEGEND,
  LIME_METRIC_HELP,
  LIME_PLAIN_DIRECTION_LABELS,
  formatAreaPercent,
  formatBBox,
  formatCentroid,
  formatContributionPoints,
  formatLimeDuration,
  formatLimeProgress,
  formatLimeWeight,
  formatMaskMode,
  formatR2,
  formatScoreDelta,
  formatScorePoints,
  formatTokenCount,
  imageUnavailableLabel,
  isLiveLimeExplanation,
  limeCriterionLabel,
  limeDirectionDescription,
  limeDirectionLabel,
  limeErrorLabel,
  limeFidelityLabel,
  limeJobStatusLabel,
  limePhaseLabel,
  limePlainDirectionLabel,
  limeScoreDisplayLabel,
  limeScoreTargetLabel,
  limeSimpleEffectLabel,
  limeUiCriteria,
  rankedRegions,
  regionMarkerPosition,
  stabilityRows,
} from '../src/lib/lime.ts';

function contribution(overrides: Partial<LimeContribution> = {}): LimeContribution {
  return {
    superpixel_id: 0,
    rank: 1,
    area_pixels: 100,
    area_ratio: 0.25,
    centroid_x: 10,
    centroid_y: 20,
    bbox: { x1: 0, y1: 0, x2: 20, y2: 30 },
    contribution: 0.12,
    contribution_points: 12,
    direction: 'positive',
    ...overrides,
  };
}

function explanation(overrides: Partial<LimeExplanation> = {}): LimeExplanation {
  return {
    id: 1,
    batch_id: 1,
    product_id: 1,
    track_id: 1,
    criterion: 'scratches_cracks',
    criterion_label: 'Rayures et fissures',
    stored_probability: 0.42,
    stored_score_points: 42,
    reference_probability: 0.42,
    reference_score_points: 42,
    local_pred_probability: 0.41,
    local_pred_score_points: 41,
    intercept_probability: 0.2,
    intercept_score_points: 20,
    local_model_r2: 0.81,
    contributions: [contribution()],
    top_regions: [contribution()],
    perturbation_summary: {
      requested_perturbations: 40,
      requested_superpixels: 6,
      actual_superpixels: 4,
      unique_masks_evaluated: 41,
      api_calls_successful: 41,
      api_calls_attempted: 42,
      retries: 1,
      cache_hits: 0,
      tokens: { total_tokens: 1000 },
      duration_ms: 1500,
      api_latency_ms_avg: 100,
      api_latency_ms_max: 300,
      reference_probability: 0.42,
      reference_score_points: 42,
      all_masked_probability: 0.2,
      all_masked_score_points: 20,
      all_masked_delta_points: -22,
      min_probability: 0.2,
      max_probability: 0.5,
      mean_probability: 0.35,
      std_probability: 0.1,
      min_score_points: 20,
      max_score_points: 50,
      mean_score_points: 35,
      std_score_points: 10,
      changed_count: 12,
      changed_threshold_points: 1,
      clarity_mean_probability: 0.1,
      clarity_max_probability: 0.2,
      score_delta_vs_stored_points: 0,
    },
    parameters: {
      num_perturbations: 40,
      num_superpixels: 6,
      seed: 42,
      mask_mode: 'mean',
      weak_threshold: 0.01,
      jpeg_quality: 95,
      compactness: 10,
    },
    model_information: {
      gemini_model: 'gemini-decision-1',
      gemini_api_version: 'v1',
      gemini_mode: 'live',
      is_mock: false,
      simulated: false,
      prompt_reused: true,
      shared_context_reused: true,
      questions_count: 7,
      image_resolution: 'high',
      score_target: 'noul_probability',
      score_display: 'probability_times_100',
      scores_calibrated: false,
      lime_version: '0.2.0.1',
      skimage_version: '0.26.0',
      segmentation: 'slic',
      mask_mode: 'mean',
      image_encoding: 'jpeg',
      jpeg_quality: 95,
      actual_superpixels: 4,
      criterion_label: 'Rayures et fissures',
      criteria_available: [
        'scratches_cracks',
        'deformation',
        'cap_closure',
        'label_damage',
        'stains',
        'leakage',
        'image_clarity_insufficient',
      ],
    },
    images: {
      original: { kind: 'original', available: true, image_url: '/api/x', width: 80, height: 140 },
      segmentation: {
        kind: 'segmentation',
        available: true,
        image_url: '/api/y',
        width: 80,
        height: 140,
      },
      heatmap: { kind: 'heatmap', available: true, image_url: '/api/z', width: 80, height: 140 },
      overlay: { kind: 'overlay', available: true, image_url: '/api/w', width: 80, height: 140 },
    },
    stability: null,
    caveats: ['c1'],
    guardrails: {
      scores_calibrated: false,
      is_causal_proof: false,
      defect_localization_available: false,
      influential_regions_are_certain_localization: false,
      gemini_internal_reasoning_available: false,
      perturbation_analysis: 'local_occlusion_sensitivity',
    },
    schema_version: '1.0',
    created_at: '2026-12-22T10:00:00',
    ...overrides,
  };
}

test('criterion, direction, job and phase labels are translated', () => {
  assert.equal(Object.keys(LIME_CRITERION_LABELS).length, 7);
  assert.equal(LIME_CRITERION_ORDER.length, 7);
  assert.equal(limeCriterionLabel('scratches_cracks'), 'Rayures et fissures');
  assert.equal(limeCriterionLabel('deformation'), 'Déformation du flacon');
  assert.equal(limeCriterionLabel('cap_closure'), 'État du bouchon et fermeture');
  assert.equal(limeCriterionLabel('label_damage'), "État et position de l'étiquette");
  assert.equal(limeCriterionLabel('stains'), 'Taches et salissures');
  assert.equal(limeCriterionLabel('leakage'), 'Fuite visible');
  assert.equal(
    limeCriterionLabel('image_clarity_insufficient'),
    "Qualité et visibilité de l'image",
  );
  assert.equal(limeCriterionLabel('custom'), 'custom');
  assert.deepEqual(limeUiCriteria(null), [...LIME_CRITERION_ORDER]);
  assert.deepEqual(
    limeUiCriteria(['image_clarity_insufficient', 'stains', 'custom_criterion']),
    ['stains', 'image_clarity_insufficient', 'custom_criterion'],
  );
  assert.equal(limeDirectionLabel('positive'), 'Contribution positive');
  assert.equal(limeDirectionLabel('negative'), 'Contribution négative');
  assert.equal(limeDirectionLabel('weak'), 'Contribution faible');
  assert.match(limeDirectionDescription('positive'), /fait baisser/);
  assert.match(limeDirectionDescription('negative'), /fait augmenter/);
  assert.match(limeDirectionDescription('weak'), /négligeable/);
  assert.equal(LIME_LEGEND.length, 3);
  assert.deepEqual(
    LIME_LEGEND.map((item) => item.direction),
    ['positive', 'negative', 'weak'],
  );
  assert.equal(limeJobStatusLabel('running'), 'En cours');
  assert.equal(limeJobStatusLabel('completed'), 'Terminé');
  assert.equal(limePhaseLabel('evaluating'), 'Évaluation des images perturbées');
  assert.equal(limePhaseLabel('unknown_phase'), 'unknown_phase');
});

test('LIME error labels explain refusals and HTTP 429 without inventing results', () => {
  assert.match(limeErrorLabel('lime_requires_live_gemini'), /mode live/);
  assert.match(limeErrorLabel('lime_unavailable_simulated_product'), /simulée/);
  assert.match(limeErrorLabel('lime_unavailable_fallback'), /repli sécurisé/);
  assert.match(limeErrorLabel('crop_unavailable'), /crop/);
  assert.match(limeErrorLabel('lime_job_conflict'), /déjà en cours/);
  assert.match(limeErrorLabel('quota_exceeded'), /429/);
  assert.match(limeErrorLabel('quota_exceeded'), /cache/);
  assert.match(limeErrorLabel('cancelled'), /annulée/);
  assert.equal(limeErrorLabel('custom_code', 'Message brut'), 'Message brut');
  assert.equal(limeErrorLabel('custom_code'), 'Erreur LIME (custom_code).');
});

test('score and contribution formatting stays in points, never percent', () => {
  assert.equal(formatScorePoints(42), '42,0 pts');
  assert.equal(formatScorePoints(42.345, 2), '42,35 pts');
  assert.equal(formatScorePoints(null), '—');
  assert.equal(formatScorePoints(Number.NaN), '—');
  assert.equal(formatContributionPoints(12.5), '+12,5 pts');
  assert.equal(formatContributionPoints(-7.25, 2), '−7,25 pts');
  assert.equal(formatContributionPoints(0), '0,0 pts');
  assert.equal(formatContributionPoints(null), '—');
  assert.equal(formatScoreDelta(-22), '−22,0 pts');
  assert.equal(formatScoreDelta(3), '+3,0 pts');
  assert.equal(formatScoreDelta(null), '—');
  assert.equal(formatLimeWeight(0.123456), '0,1235');
  assert.equal(formatLimeWeight(-0.05, 2), '-0,05');
  assert.equal(formatLimeWeight(null), '—');
  assert.equal(formatR2(0.81234), '0,812');
  assert.equal(formatR2(null), '—');
  assert.equal(formatMaskMode('mean'), 'Couleur moyenne du superpixel');
  assert.equal(formatMaskMode('black'), 'Noir');
  assert.equal(formatMaskMode('gray'), 'Gris');
  assert.equal(formatMaskMode('other'), 'other');
  assert.equal(limeScoreTargetLabel('noul_probability'), 'Probabilité P(vrai) brute (champ noul)');
  assert.equal(limeScoreDisplayLabel('probability_times_100'), 'Points (P(vrai) × 100)');
  assert.equal(limeScoreDisplayLabel('other'), 'other');
});

test('duration, progress, geometry and token formatting handle missing values', () => {
  assert.equal(formatLimeDuration(950), '950 ms');
  assert.equal(formatLimeDuration(1500), '1,5 s');
  assert.equal(formatLimeDuration(null), '—');
  assert.equal(formatLimeDuration(-1), '—');
  assert.equal(formatLimeProgress(3, 10, 30), '3 / 10 (30 %)');
  assert.equal(formatLimeProgress(0, 0, Number.NaN), '0 / 0 (0 %)');
  assert.equal(formatAreaPercent(0.256), '25,6 %');
  assert.equal(formatAreaPercent(null), '—');
  assert.equal(formatCentroid(10.4, 20.6), 'x 10, y 21 px');
  assert.equal(formatCentroid(Number.NaN, 1), '—');
  assert.equal(formatBBox({ x1: 1, y1: 2, x2: 3, y2: 4 }), 'x 1–3, y 2–4');
  assert.equal(formatBBox(null), '—');
  assert.equal(formatTokenCount(12345), '12\u202f345');
  assert.equal(formatTokenCount(null), '—');
  assert.match(imageUnavailableLabel(false, 'overlay'), /indisponible/);
  assert.match(imageUnavailableLabel(true, 'heatmap'), /échec du chargement/);
});

test('ranked regions, live detection and stability rows never fabricate data', () => {
  const first = contribution({ superpixel_id: 1, rank: 1, contribution: 0.2 });
  const second = contribution({ superpixel_id: 2, rank: 2, contribution: -0.1 });
  const withTop = explanation({ top_regions: [first] });
  assert.deepEqual(rankedRegions(withTop), [first]);

  const withoutTop = explanation({ top_regions: [], contributions: [second, first] });
  assert.deepEqual(
    rankedRegions(withoutTop).map((item) => item.superpixel_id),
    [1, 2],
  );

  assert.equal(isLiveLimeExplanation(explanation()), true);
  assert.equal(
    isLiveLimeExplanation(
      explanation({
        model_information: {
          ...explanation().model_information,
          is_mock: true,
        },
      }),
    ),
    false,
  );
  assert.equal(
    isLiveLimeExplanation(
      explanation({
        model_information: {
          ...explanation().model_information,
          gemini_mode: 'mock',
        },
      }),
    ),
    false,
  );

  assert.deepEqual(stabilityRows(null), []);
  assert.deepEqual(stabilityRows({}), []);
  const rows = stabilityRows({
    runs: 3,
    seeds: [42, 43],
    mean_abs_contribution_delta_points: 1.234,
    spearman_rank_correlation: 0.9123,
    sign_agreement: true,
    top_region_match_rate: 0.667,
    nested: { ignored: true },
    missing: null,
    custom_metric: 7.5,
  });
  const byLabel = Object.fromEntries(rows.map((row) => [row.label, row.value]));
  assert.equal(byLabel['Répétitions'], '3');
  assert.equal(byLabel['Graine(s)'], '42, 43');
  assert.equal(byLabel['Écart absolu moyen des contributions'], '1,23 pts');
  assert.equal(byLabel['Corrélation de rang (Spearman)'], '0,912');
  assert.equal(byLabel['Accord de signe'], 'Oui');
  assert.equal(byLabel['Taux de correspondance de la région principale'], '0,667');
  assert.equal(byLabel['custom_metric'], '7,5');
  assert.equal('nested' in byLabel, false);
  assert.equal('missing' in byLabel, false);
});

test('plain-language labels, image titles and legend use simple French', () => {
  assert.equal(limePlainDirectionLabel('positive'), 'Augmente le score');
  assert.equal(limePlainDirectionLabel('negative'), 'Diminue le score');
  assert.equal(limePlainDirectionLabel('weak'), 'Influence faible');
  assert.deepEqual(LIME_PLAIN_DIRECTION_LABELS, {
    positive: 'Augmente le score',
    negative: 'Diminue le score',
    weak: 'Influence faible',
  });
  assert.equal(limeSimpleEffectLabel('positive'), 'augmente le score');
  assert.equal(limeSimpleEffectLabel('negative'), 'diminue le score');
  assert.equal(limeSimpleEffectLabel('weak'), 'influence faible');

  assert.equal(limeFidelityLabel('low'), 'Fidélité locale faible');
  assert.equal(limeFidelityLabel('moderate'), 'Fidélité locale modérée');
  assert.equal(limeFidelityLabel('good'), 'Bonne fidélité locale');
  assert.equal(limeFidelityLabel('unavailable'), 'Fidélité locale non disponible');
  assert.equal(limeFidelityLabel('custom'), 'custom');
  assert.equal(Object.keys(LIME_FIDELITY_LABELS).length, 4);

  assert.deepEqual(
    LIME_LEGEND.map((item) => item.label),
    ['Orange — augmente le score', 'Bleu — diminue le score', 'Gris — influence faible'],
  );
  assert.match(LIME_LEGEND[0].description, /positivement/);
  assert.match(LIME_LEGEND[1].description, /négativement/);
  assert.match(LIME_LEGEND[2].description, /négligeable/);

  assert.equal(LIME_IMAGE_LABELS.original, 'Image analysée');
  assert.equal(LIME_IMAGE_LABELS.segmentation, 'Découpage en régions (superpixels)');
  assert.equal(LIME_IMAGE_LABELS.heatmap, 'Carte des influences');
  assert.equal(LIME_IMAGE_LABELS.overlay, 'Influence superposée à l’image');
  assert.match(LIME_IMAGE_DESCRIPTIONS.heatmap, /orange pour une augmentation/);
  assert.match(LIME_IMAGE_DESCRIPTIONS.heatmap, /bleu pour une diminution/);
  assert.match(LIME_IMAGE_DESCRIPTIONS.heatmap, /gris pour une influence faible/);
  assert.match(LIME_IMAGE_DESCRIPTIONS.overlay, /restent inchangées/);
});

test('metric help documents project thresholds and non-probability R2', () => {
  assert.match(LIME_METRIC_HELP.perturbations, /minimum technique 20/);
  assert.match(LIME_METRIC_HELP.perturbations, /recommandée 40/);
  assert.match(LIME_METRIC_HELP.superpixels, /minimum technique 4/);
  assert.match(LIME_METRIC_HELP.superpixels, /8 à 12/);
  assert.match(LIME_METRIC_HELP.localR2, /ni une probabilité de confiance ni une garantie/);
  assert.match(LIME_METRIC_HELP.centroid, /pixels/);
  assert.match(LIME_METRIC_HELP.bbox, /rectangle/);
  assert.match(LIME_METRIC_HELP.contribution, /pas un défaut/);
  assert.match(LIME_METRIC_HELP.position, /ne localise pas un défaut/);
});

test('region markers follow image geometry and reject invalid coordinates', () => {
  assert.deepEqual(regionMarkerPosition(contribution({ centroid_x: 10, centroid_y: 20 }), 80, 140), {
    leftPercent: 12.5,
    topPercent: 14.285714285714285,
  });
  assert.deepEqual(
    regionMarkerPosition(contribution({ centroid_x: 0, centroid_y: 0 }), 80, 140),
    { leftPercent: 3, topPercent: 3 },
  );
  assert.deepEqual(
    regionMarkerPosition(contribution({ centroid_x: 80, centroid_y: 140 }), 80, 140),
    { leftPercent: 97, topPercent: 97 },
  );
  assert.equal(
    regionMarkerPosition(contribution({ centroid_x: Number.NaN, centroid_y: 20 }), 80, 140),
    null,
  );
  assert.equal(
    regionMarkerPosition(contribution({ centroid_x: 90, centroid_y: 20 }), 80, 140),
    null,
  );
  assert.equal(
    regionMarkerPosition(contribution({ centroid_x: 10, centroid_y: 20 }), 0, 140),
    null,
  );
  assert.equal(
    regionMarkerPosition(contribution({ centroid_x: 10, centroid_y: 20 }), null, 140),
    null,
  );
});
