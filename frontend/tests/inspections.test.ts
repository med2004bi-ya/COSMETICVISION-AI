import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  batchDurationSeconds,
  countVerdicts,
  filterProducts,
  isActiveStatus,
  isTerminalStatus,
  paginationRange,
  parseApiDate,
  pollIntervalMs,
  productConformityRate,
  stageIndex,
  topScore,
} from '../src/lib/inspections.ts';
import type {
  BatchSummary,
  ProductInspection,
  Verdict,
} from '../src/api/types.ts';

function product(overrides: Partial<ProductInspection> & { id: number }): ProductInspection {
  const verdict: Verdict = overrides.verdict ?? 'CONFORME';
  return {
    batch_id: 1,
    track_id: overrides.id,
    frame_number: 10,
    timestamp_seconds: 1.5,
    crop_url: null,
    yolo_confidence: 0.9,
    sharpness_score: 0.8,
    visibility_score: 0.7,
    verdict,
    severity: verdict === 'CONFORME' ? 'NONE' : verdict === 'NON_CONFORME' ? 'HIGH' : 'LOW',
    defect_scores: {},
    detected_defects: [],
    decision_reasons: [],
    is_mock: false,
    decision_source: 'gemini',
    gemini_error_code: null,
    ...overrides,
  };
}

test('status helpers distinguish terminal and active batches', () => {
  assert.equal(isTerminalStatus('COMPLETED'), true);
  assert.equal(isTerminalStatus('FAILED'), true);
  assert.equal(isTerminalStatus('PENDING'), false);
  assert.equal(isTerminalStatus('PROCESSING'), false);
  assert.equal(isActiveStatus('PENDING'), true);
  assert.equal(isActiveStatus('PROCESSING'), true);
  assert.equal(isActiveStatus('COMPLETED'), false);
  assert.equal(isActiveStatus('FAILED'), false);
});

test('stageIndex follows the pipeline order and marks failed as -1', () => {
  assert.equal(stageIndex('queued'), 0);
  assert.equal(stageIndex('analyzing'), 1);
  assert.equal(stageIndex('deciding'), 2);
  assert.equal(stageIndex('completed'), 3);
  assert.equal(stageIndex('failed'), -1);
});

test('pollIntervalMs only polls active batches', () => {
  assert.equal(pollIntervalMs('PENDING'), 1500);
  assert.equal(pollIntervalMs('PROCESSING'), 1000);
  assert.equal(pollIntervalMs('COMPLETED'), null);
  assert.equal(pollIntervalMs('FAILED'), null);
});

test('filterProducts filters by verdict and free-text query', () => {
  const products = [
    product({ id: 1, verdict: 'CONFORME', detected_defects: [], track_id: 10 }),
    product({ id: 2, verdict: 'NON_CONFORME', detected_defects: ['stains'], track_id: 3 }),
    product({ id: 3, verdict: 'A_VERIFIER', decision_source: 'fallback', decision_reasons: ['no_acceptable_crop'], track_id: 7 }),
  ];

  assert.equal(filterProducts(products, {}).length, 3);
  assert.equal(filterProducts(products, { verdict: 'ALL' }).length, 3);
  assert.deepEqual(
    filterProducts(products, { verdict: 'NON_CONFORME' }).map((item) => item.id),
    [2],
  );
  assert.deepEqual(
    filterProducts(products, { query: '#7' }).map((item) => item.id),
    [3],
  );
  assert.deepEqual(
    filterProducts(products, { query: 'STAIN' }).map((item) => item.id),
    [2],
  );
  assert.deepEqual(
    filterProducts(products, { query: 'no_acceptable' }).map((item) => item.id),
    [3],
  );
  assert.deepEqual(
    filterProducts(products, { query: 'track 10' }).map((item) => item.id),
    [1],
  );
  assert.deepEqual(
    filterProducts(products, { verdict: 'CONFORME', query: 'stain' }),
    [],
  );
});

test('countVerdicts and conformity rate', () => {
  const products = [
    product({ id: 1, verdict: 'CONFORME' }),
    product({ id: 2, verdict: 'CONFORME' }),
    product({ id: 3, verdict: 'NON_CONFORME' }),
    product({ id: 4, verdict: 'A_VERIFIER' }),
  ];
  const counts = countVerdicts(products);
  assert.deepEqual(counts, { total: 4, conforming: 2, nonConforming: 1, toVerify: 1 });
  assert.equal(productConformityRate(counts), 50);
  assert.equal(productConformityRate(countVerdicts([])), null);
});

test('topScore picks the highest probability and handles empty input', () => {
  assert.equal(topScore({}), null);
  const top = topScore({
    scratches_cracks: { probability: 0.4, confidence: 0.9 },
    stains: { probability: 0.9, confidence: 0.8 },
    leakage: { probability: Number.NaN, confidence: 0.2 },
  });
  assert.deepEqual(top, { key: 'stains', probability: 0.9, confidence: 0.8 });
});

test('parseApiDate treats naive backend timestamps as UTC', () => {
  assert.equal(parseApiDate('2026-12-16T20:05:49'), Date.UTC(2026, 11, 16, 20, 5, 49));
  assert.equal(parseApiDate('2026-12-16T20:05:49Z'), Date.UTC(2026, 11, 16, 20, 5, 49));
  assert.equal(parseApiDate(''), null);
  assert.equal(parseApiDate(null), null);
  assert.equal(parseApiDate('invalid'), null);
});

test('batchDurationSeconds computes completion duration', () => {
  const base = {
    id: 1,
    original_filename: 'a.mp4',
    status: 'COMPLETED',
    is_mock: false,
    total_frames: 10,
    processed_frames: 10,
    total_products: 1,
    inspected_products: 1,
    conforming_count: 1,
    non_conforming_count: 0,
    verification_count: 0,
    progress_percent: 100,
    stage: 'completed',
    error_message: null,
    video_url: null,
    results_url: '/api/inspections/1/results',
    report_csv_url: '/api/inspections/1/report/csv',
    report_json_url: '/api/inspections/1/report/json',
  } as const satisfies Partial<BatchSummary>;

  const completed: BatchSummary = {
    ...base,
    created_at: '2026-12-16T20:00:00',
    completed_at: '2026-12-16T20:00:15.5',
  };
  assert.equal(batchDurationSeconds(completed), 15.5);

  const running: BatchSummary = {
    ...base,
    created_at: '2026-12-16T20:00:00',
    completed_at: null,
  };
  assert.equal(batchDurationSeconds(running), null);

  const negative: BatchSummary = {
    ...base,
    created_at: '2026-12-16T20:00:10',
    completed_at: '2026-12-16T20:00:00',
  };
  assert.equal(batchDurationSeconds(negative), null);
});

test('paginationRange computes bounds and page count', () => {
  assert.deepEqual(paginationRange(1, 20, 0), { from: 0, to: 0, pages: 1 });
  assert.deepEqual(paginationRange(1, 20, 45), { from: 1, to: 20, pages: 3 });
  assert.deepEqual(paginationRange(3, 20, 45), { from: 41, to: 45, pages: 3 });
  assert.deepEqual(paginationRange(2, 10, 12), { from: 11, to: 12, pages: 2 });
});
