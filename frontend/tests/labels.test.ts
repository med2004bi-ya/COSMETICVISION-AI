import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  CLARITY_KEY,
  DEFECT_KEYS,
  DEFECT_LABELS,
  VERDICT_LABELS,
  defectLabel,
  rankDefects,
} from '../src/lib/labels.ts';

test('verdict codes stay French and stable', () => {
  assert.deepEqual(Object.keys(VERDICT_LABELS), ['CONFORME', 'NON_CONFORME', 'A_VERIFIER']);
  assert.equal(VERDICT_LABELS.CONFORME, 'Conforme');
  assert.equal(VERDICT_LABELS.NON_CONFORME, 'Non conforme');
  assert.equal(VERDICT_LABELS.A_VERIFIER, 'À vérifier');
});

test('six defect keys plus the clarity question', () => {
  assert.equal(DEFECT_KEYS.length, 6);
  assert.equal(CLARITY_KEY, 'image_clarity_insufficient');
  assert.ok(CLARITY_KEY in DEFECT_LABELS);
  for (const key of DEFECT_KEYS) {
    assert.ok(key in DEFECT_LABELS, `missing label for ${key}`);
    assert.equal(defectLabel(key), DEFECT_LABELS[key]);
  }
  assert.equal(defectLabel('unknown_key'), 'unknown_key');
});

test('rankDefects sorts by probability and applies the limit', () => {
  const ranked = rankDefects(
    {
      scratches_cracks: { probability: 0.2, confidence: 0.9 },
      deformation: { probability: 0.8, confidence: 0.7 },
      stains: { probability: 0.5, confidence: 0.6 },
      leakage: { probability: 0.1, confidence: 0.5 },
    },
    3,
  );
  assert.deepEqual(
    ranked.map((item) => item.key),
    ['deformation', 'stains', 'scratches_cracks'],
  );
  assert.equal(ranked[0].label, 'Déformation');
  assert.equal(ranked[0].probability, 0.8);
});

test('rankDefects ignores malformed scores and handles an empty map', () => {
  assert.deepEqual(rankDefects({}), []);
  const ranked = rankDefects({
    stains: { probability: Number.NaN, confidence: 0.5 },
    leakage: { probability: 0.3, confidence: 0.4 },
  });
  assert.deepEqual(
    ranked.map((item) => item.key),
    ['leakage'],
  );
});
