// Pure helpers for inspection results (no React, no DOM) so they can be tested
// directly with Node's built-in test runner.

import type {
  BatchStatus,
  BatchSummary,
  ProductInspection,
  ProgressStage,
  Verdict,
} from '../api/types.ts';

export const TERMINAL_STATUSES: ReadonlySet<BatchStatus> = new Set([
  'COMPLETED',
  'FAILED',
]);

export function isTerminalStatus(status: BatchStatus): boolean {
  return TERMINAL_STATUSES.has(status);
}

export function isActiveStatus(status: BatchStatus): boolean {
  return status === 'PENDING' || status === 'PROCESSING';
}

export const STAGE_ORDER: readonly ProgressStage[] = [
  'queued',
  'analyzing',
  'deciding',
  'completed',
];

/** 0-based index of a stage in the pipeline; -1 for "failed". */
export function stageIndex(stage: ProgressStage): number {
  if (stage === 'failed') return -1;
  return STAGE_ORDER.indexOf(stage);
}

export interface ProductFilters {
  verdict?: Verdict | 'ALL';
  query?: string;
}

export function filterProducts(
  products: readonly ProductInspection[],
  filters: ProductFilters,
): ProductInspection[] {
  const verdict = filters.verdict && filters.verdict !== 'ALL' ? filters.verdict : null;
  const query = (filters.query ?? '').trim().toLowerCase();

  return products.filter((product) => {
    if (verdict && product.verdict !== verdict) return false;
    if (!query) return true;
    const haystack = [
      `#${product.track_id}`,
      `track ${product.track_id}`,
      product.track_id.toString(),
      ...product.detected_defects,
      ...product.decision_reasons,
    ]
      .join(' ')
      .toLowerCase();
    return haystack.includes(query);
  });
}

export interface VerdictCounts {
  total: number;
  conforming: number;
  nonConforming: number;
  toVerify: number;
}

export function countVerdicts(products: readonly ProductInspection[]): VerdictCounts {
  const counts: VerdictCounts = {
    total: products.length,
    conforming: 0,
    nonConforming: 0,
    toVerify: 0,
  };
  for (const product of products) {
    if (product.verdict === 'CONFORME') counts.conforming += 1;
    else if (product.verdict === 'NON_CONFORME') counts.nonConforming += 1;
    else counts.toVerify += 1;
  }
  return counts;
}

/** Percentage (0-100) of products that are CONFORME, or null when empty. */
export function productConformityRate(counts: VerdictCounts): number | null {
  if (counts.total <= 0) return null;
  return (counts.conforming / counts.total) * 100;
}

/** Top defect/question by probability; null when no scores exist. */
export function topScore(
  scores: Record<string, { probability: number; confidence: number }>,
): { key: string; probability: number; confidence: number } | null {
  let best: { key: string; probability: number; confidence: number } | null = null;
  for (const [key, score] of Object.entries(scores)) {
    if (!score || !Number.isFinite(score.probability)) continue;
    if (best === null || score.probability > best.probability) {
      best = { key, probability: score.probability, confidence: score.confidence };
    }
  }
  return best;
}

/** Polling interval (ms) depending on batch status; null stops polling. */
export function pollIntervalMs(status: BatchStatus): number | null {
  if (status === 'PENDING') return 1500;
  if (status === 'PROCESSING') return 1000;
  return null;
}

/** Duration in seconds between creation and completion, or null. */
export function batchDurationSeconds(batch: BatchSummary): number | null {
  if (!batch.completed_at) return null;
  const start = parseApiDate(batch.created_at);
  const end = parseApiDate(batch.completed_at);
  if (start === null || end === null) return null;
  const seconds = (end - start) / 1000;
  return seconds >= 0 ? seconds : null;
}

/** Backend timestamps are naive UTC ISO strings; parse them as UTC. */
export function parseApiDate(value: string | null | undefined): number | null {
  if (!value) return null;
  const iso = /[zZ]$|[+-]\d\d:?\d\d$/.test(value) ? value : `${value}Z`;
  const time = Date.parse(iso);
  return Number.isNaN(time) ? null : time;
}

export function paginationRange(
  page: number,
  limit: number,
  total: number,
): { from: number; to: number; pages: number } {
  const pages = Math.max(1, Math.ceil(total / Math.max(1, limit)));
  if (total <= 0) return { from: 0, to: 0, pages };
  const from = (page - 1) * limit + 1;
  const to = Math.min(page * limit, total);
  return { from, to, pages };
}
