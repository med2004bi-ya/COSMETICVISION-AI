import { request } from './client';
import type {
  BatchProgress,
  BatchStatus,
  BatchSummary,
  HealthResponse,
  HistoryResponse,
  LimeExplanation,
  LimeJob,
  LimeJobCreateRequest,
  LimeJobStartResponse,
  LimeStatusResponse,
  ProductXaiResponse,
  ResultsResponse,
  SettingsResponse,
  XaiCriteriaResponse,
  XaiEvidenceResponse,
  XaiTraceResponse,
} from './types';

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return request<HealthResponse>('/health', { signal });
}

export function getSettings(signal?: AbortSignal): Promise<SettingsResponse> {
  return request<SettingsResponse>('/settings', { signal });
}

export interface HistoryParams {
  page?: number;
  limit?: number;
  status?: BatchStatus;
}

export function getHistory(
  params: HistoryParams = {},
  signal?: AbortSignal,
): Promise<HistoryResponse> {
  const search = new URLSearchParams();
  if (params.page !== undefined) search.set('page', String(params.page));
  if (params.limit !== undefined) search.set('limit', String(params.limit));
  if (params.status) search.set('status', params.status);
  const query = search.toString();
  return request<HistoryResponse>(`/history${query ? `?${query}` : ''}`, { signal });
}

export function getInspection(batchId: number, signal?: AbortSignal): Promise<BatchSummary> {
  return request<BatchSummary>(`/inspections/${batchId}`, { signal });
}

export function getProgress(batchId: number, signal?: AbortSignal): Promise<BatchProgress> {
  return request<BatchProgress>(`/inspections/${batchId}/progress`, { signal });
}

export function getResults(batchId: number, signal?: AbortSignal): Promise<ResultsResponse> {
  return request<ResultsResponse>(`/inspections/${batchId}/results`, { signal });
}

function productXaiPath(batchId: number, trackId: number, suffix?: string): string {
  const base = `/inspections/${batchId}/products/${trackId}/xai`;
  return suffix ? `${base}/${suffix}` : base;
}

export function getProductXai(
  batchId: number,
  trackId: number,
  signal?: AbortSignal,
): Promise<ProductXaiResponse> {
  return request<ProductXaiResponse>(productXaiPath(batchId, trackId), { signal });
}

export function getProductXaiCriteria(
  batchId: number,
  trackId: number,
  signal?: AbortSignal,
): Promise<XaiCriteriaResponse> {
  return request<XaiCriteriaResponse>(productXaiPath(batchId, trackId, 'criteria'), { signal });
}

export function getProductXaiEvidence(
  batchId: number,
  trackId: number,
  signal?: AbortSignal,
): Promise<XaiEvidenceResponse> {
  return request<XaiEvidenceResponse>(productXaiPath(batchId, trackId, 'evidence'), { signal });
}

export function getProductXaiTrace(
  batchId: number,
  trackId: number,
  signal?: AbortSignal,
): Promise<XaiTraceResponse> {
  return request<XaiTraceResponse>(productXaiPath(batchId, trackId, 'trace'), { signal });
}

// ---------------------------------------------------------------------------
// On-demand LIME XAI
// ---------------------------------------------------------------------------
function productLimePath(batchId: number, trackId: number, suffix?: string): string {
  const base = `/inspections/${batchId}/products/${trackId}/lime`;
  return suffix ? `${base}/${suffix}` : base;
}

export function getLimeStatus(
  batchId: number,
  trackId: number,
  signal?: AbortSignal,
): Promise<LimeStatusResponse> {
  return request<LimeStatusResponse>(productLimePath(batchId, trackId), { signal });
}

export function startLimeJob(
  batchId: number,
  trackId: number,
  payload: LimeJobCreateRequest,
): Promise<LimeJobStartResponse> {
  return request<LimeJobStartResponse>(productLimePath(batchId, trackId, 'jobs'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function getLimeJob(
  batchId: number,
  trackId: number,
  jobId: string,
  signal?: AbortSignal,
): Promise<LimeJob> {
  return request<LimeJob>(productLimePath(batchId, trackId, `jobs/${encodeURIComponent(jobId)}`), {
    signal,
  });
}

export function cancelLimeJob(
  batchId: number,
  trackId: number,
  jobId: string,
): Promise<LimeJob> {
  return request<LimeJob>(
    productLimePath(batchId, trackId, `jobs/${encodeURIComponent(jobId)}/cancel`),
    { method: 'POST' },
  );
}

export function getLimeExplanation(
  batchId: number,
  trackId: number,
  criterion: string,
  signal?: AbortSignal,
): Promise<LimeExplanation> {
  return request<LimeExplanation>(
    productLimePath(batchId, trackId, `explanations/${encodeURIComponent(criterion)}`),
    { signal },
  );
}

/** Only the three decision thresholds are accepted by the backend. */
export type SettingsUpdatePayload = Partial<{
  defect_non_conforme_threshold: number;
  defect_verifier_threshold: number;
  clarity_insufficient_threshold: number;
}> & { reset?: boolean };

export function updateSettings(payload: SettingsUpdatePayload): Promise<SettingsResponse> {
  return request<SettingsResponse>('/settings', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}
