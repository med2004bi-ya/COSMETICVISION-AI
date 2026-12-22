import { test } from 'node:test';
import assert from 'node:assert/strict';
import type { XaiCriterionResult } from '../src/api/types.ts';
import { formatPercent } from '../src/lib/format.ts';
import {
  EVIDENCE_LABELS,
  RESULT_LABELS,
  SCORE_CAVEAT,
  buildCriterionThresholdSummary,
  criterionResultTone,
  cropQualityRows,
  decisionSourceLabel,
  evidenceReasonLabel,
  formatScoreValue,
  formatSeconds,
  formatThresholdValue,
  formatTraceValue,
  modelModeLabel,
  qualityReasonLabel,
  resultLabel,
  splitExplanation,
  thresholdSourceLabel,
} from '../src/lib/xai.ts';

function criterion(overrides: Partial<XaiCriterionResult> = {}): XaiCriterionResult {
  return {
    key: 'scratches_cracks',
    label: 'Rayures et fissures',
    kind: 'defect',
    available: true,
    probability: 0.42,
    confidence: 0.58,
    flagged: false,
    thresholds: { defect_verifier: 0.35, defect_non_conforme: 0.75 },
    result: 'defaut_a_verifier',
    result_label: 'Défaut à vérifier',
    threshold_comparison: 'P(vrai) = 0,420 ≥ 0,35 (seuil de vérification)',
    score_interpretation: SCORE_CAVEAT,
    uncertainty_note: 'Indice de confiance API non calibré.',
    note: 'Contrôle humain requis.',
    ...overrides,
  };
}

test('criterion tones and French result labels cover every backend result code', () => {
  assert.equal(criterionResultTone('defaut_confirme'), 'danger');
  assert.equal(criterionResultTone('defaut_a_verifier'), 'warning');
  assert.equal(criterionResultTone('signal_non_confirme'), 'warning');
  assert.equal(criterionResultTone('conforme'), 'ok');
  assert.equal(criterionResultTone('qualite_acceptable'), 'ok');
  assert.equal(criterionResultTone('qualite_insuffisante'), 'warning');
  assert.equal(criterionResultTone('sous_le_seuil'), 'neutral');
  assert.equal(criterionResultTone('non_evalue'), 'neutral');
  assert.equal(criterionResultTone('unknown_code'), 'neutral');

  assert.equal(resultLabel('defaut_confirme'), 'Défaut confirmé');
  assert.equal(resultLabel('non_evalue'), 'Non évalué');
  assert.equal(resultLabel('unknown_code'), 'unknown_code');
  assert.equal(Object.keys(RESULT_LABELS).length, 8);
  for (const label of Object.values(RESULT_LABELS)) {
    assert.ok(label.trim().length > 0);
  }
  assert.deepEqual(Object.keys(EVIDENCE_LABELS), ['original', 'annotated', 'crop']);
});

test('score and threshold formatting never invents a value', () => {
  assert.equal(formatScoreValue(0.42), formatPercent(42, 1));
  assert.equal(formatScoreValue(0), formatPercent(0, 1));
  assert.equal(formatScoreValue(null), '—');
  assert.equal(formatScoreValue(Number.NaN), '—');
  assert.equal(formatThresholdValue(0.35), formatPercent(35, 0));
  assert.equal(formatThresholdValue(0.5), formatPercent(50, 0));
  assert.equal(formatThresholdValue(null), '—');
  assert.equal(formatSeconds(0.5), '0,50 s');
  assert.equal(formatSeconds(null), '—');
});

test('evidence and quality reasons are translated to explicit French states', () => {
  assert.match(evidenceReasonLabel('legacy_xai_not_recorded'), /antérieur à la XAI/);
  assert.match(evidenceReasonLabel('invalid_evidence_path'), /contrôle de sécurité/);
  assert.match(evidenceReasonLabel('no_acceptable_crop'), /Aucun crop acceptable/);
  assert.match(evidenceReasonLabel('file_missing'), /introuvable/);
  assert.equal(evidenceReasonLabel(null), 'Preuve indisponible.');
  assert.equal(evidenceReasonLabel('custom_reason'), 'Preuve indisponible (custom_reason).');
  assert.match(qualityReasonLabel('legacy_xai_not_persisted'), /non enregistrées/);
  assert.equal(qualityReasonLabel('custom'), 'Données de qualité indisponibles (custom).');
});

test('threshold sources, decision sources and model modes are labelled', () => {
  assert.match(thresholdSourceLabel('snapshot_at_decision_time'), /Instantané/);
  assert.match(thresholdSourceLabel('reconstructed_from_stored_reasons'), /lecture seule/);
  assert.match(
    thresholdSourceLabel('reconstructed_from_stored_reasons_and_current_settings'),
    /réglages actuels/,
  );
  assert.equal(thresholdSourceLabel('other_source'), 'other_source');
  assert.equal(decisionSourceLabel('gemini'), 'Gemini');
  assert.equal(decisionSourceLabel('simulated'), 'Simulation (mock)');
  assert.equal(decisionSourceLabel('fallback'), 'Repli sécurisé');
  assert.equal(modelModeLabel('live'), 'Live (API Gemini)');
  assert.equal(modelModeLabel('mock'), 'Simulation (mock)');
  assert.equal(modelModeLabel('custom'), 'custom');
});

test('criterion threshold summaries distinguish defect and clarity thresholds', () => {
  assert.deepEqual(buildCriterionThresholdSummary(criterion()), [
    `Vérification ≥ ${formatThresholdValue(0.35)}`,
    `Non-conformité ≥ ${formatThresholdValue(0.75)}`,
  ]);
  assert.deepEqual(
    buildCriterionThresholdSummary(
      criterion({
        key: 'image_clarity_insufficient',
        thresholds: { clarity_insufficient: 0.5 },
      }),
    ),
    [`Qualité insuffisante ≥ ${formatThresholdValue(0.5)}`],
  );
  assert.deepEqual(buildCriterionThresholdSummary(criterion({ thresholds: {} })), []);
});

test('explanation splitting keeps deterministic paragraphs and drops blanks', () => {
  assert.deepEqual(splitExplanation(' '), []);
  assert.deepEqual(splitExplanation('Premier paragraphe.\n\n  Second paragraphe.  '), [
    'Premier paragraphe.',
    'Second paragraphe.',
  ]);
});

test('trace and quality formatting handle booleans, arrays and missing data', () => {
  assert.equal(formatTraceValue(null), '—');
  assert.equal(formatTraceValue(true), 'Oui');
  assert.equal(formatTraceValue(false), 'Non');
  assert.equal(formatTraceValue([]), 'Aucun');
  assert.equal(formatTraceValue(['a', 'b']), 'a, b');
  assert.equal(formatTraceValue({ a: 1 }), '{"a":1}');

  assert.deepEqual(cropQualityRows(null), []);
  const rows = cropQualityRows({
    quality_score: 0.9,
    sharpness_score: 0.625,
    acceptable: false,
    rejection_reasons: [],
    width: 40,
    height: 90,
    ignored_key: 'not shown',
  });
  const byLabel = Object.fromEntries(rows.map((row) => [row.label, row.value]));
  assert.equal(byLabel['Score qualité du crop'], formatPercent(90, 1));
  assert.equal(byLabel['Netteté relative'], formatPercent(62.5, 1));
  assert.equal(byLabel['Crop acceptable'], 'Non');
  assert.equal(byLabel['Motifs de rejet'], 'Aucun');
  assert.equal(byLabel['Largeur du crop'], '40 px');
  assert.equal(byLabel['Hauteur du crop'], '90 px');
  assert.equal('ignored_key' in byLabel, false);

  const rejected = cropQualityRows({ rejection_reasons: ['flou', 'cadrage'] });
  assert.equal(rejected[0]?.value, 'flou, cadrage');
});
