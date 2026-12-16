import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  THRESHOLD_FIELDS,
  buildSettingsUpdate,
  formatThresholdInput,
  hasChanges,
  parseThresholdInput,
  toDraft,
  validateThresholdDraft,
  type ThresholdValues,
} from '../src/lib/thresholds.ts';

const current: ThresholdValues = {
  defect_non_conforme_threshold: 0.75,
  defect_verifier_threshold: 0.35,
  clarity_insufficient_threshold: 0.5,
};

test('three adjustable thresholds are exposed', () => {
  assert.deepEqual(
    THRESHOLD_FIELDS.map((field) => field.key),
    [
      'defect_non_conforme_threshold',
      'defect_verifier_threshold',
      'clarity_insufficient_threshold',
    ],
  );
});

test('parseThresholdInput accepts dot and comma decimals', () => {
  assert.equal(parseThresholdInput('0.75'), 0.75);
  assert.equal(parseThresholdInput('0,75'), 0.75);
  assert.equal(parseThresholdInput(' 1 '), 1);
  assert.equal(parseThresholdInput('0'), 0);
  assert.equal(parseThresholdInput('.5'), 0.5);
  assert.equal(parseThresholdInput(''), null);
  assert.equal(parseThresholdInput('abc'), null);
  assert.equal(parseThresholdInput('1e-3'), null);
  assert.equal(parseThresholdInput('0.5.5'), null);
});

test('formatThresholdInput avoids floating point noise', () => {
  assert.equal(formatThresholdInput(0.75), '0.75');
  assert.equal(formatThresholdInput(0.1 + 0.2), '0.3');
  assert.equal(formatThresholdInput(0.5), '0.5');
  assert.equal(formatThresholdInput(Number.NaN), '');
});

test('validateThresholdDraft accepts valid values and builds numbers', () => {
  const draft = toDraft(current);
  const result = validateThresholdDraft(draft);
  assert.deepEqual(result.errors, {});
  assert.deepEqual(result.values, current);
});

test('validateThresholdDraft rejects out-of-range and non-numeric input', () => {
  const result = validateThresholdDraft({
    defect_non_conforme_threshold: '1.2',
    defect_verifier_threshold: '-0.1',
    clarity_insufficient_threshold: '',
  });
  assert.ok(result.errors.defect_non_conforme_threshold);
  assert.ok(result.errors.defect_verifier_threshold);
  assert.ok(result.errors.clarity_insufficient_threshold);
  assert.equal(result.values, null);
});

test('validateThresholdDraft rejects verifier above non-conforming threshold', () => {
  const result = validateThresholdDraft({
    defect_non_conforme_threshold: '0.5',
    defect_verifier_threshold: '0.6',
    clarity_insufficient_threshold: '0.5',
  });
  assert.equal(Object.keys(result.errors).length, 1);
  assert.match(result.errors.defect_verifier_threshold ?? '', /dépasser/);
  assert.equal(result.values, null);

  const equal = validateThresholdDraft({
    defect_non_conforme_threshold: '0.5',
    defect_verifier_threshold: '0,5',
    clarity_insufficient_threshold: '0,5',
  });
  assert.deepEqual(equal.errors, {});
  assert.equal(equal.values?.defect_verifier_threshold, 0.5);
});

test('buildSettingsUpdate only sends changed fields', () => {
  const unchanged = buildSettingsUpdate(current, { ...current });
  assert.deepEqual(unchanged, {});
  assert.equal(hasChanges(current, { ...current }), false);

  const update = buildSettingsUpdate(current, {
    ...current,
    defect_non_conforme_threshold: 0.85,
    clarity_insufficient_threshold: 0.6,
  });
  assert.deepEqual(update, {
    defect_non_conforme_threshold: 0.85,
    clarity_insufficient_threshold: 0.6,
  });
  assert.equal(hasChanges(current, { ...current, defect_verifier_threshold: 0.4 }), true);
});
