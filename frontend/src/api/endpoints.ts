import { request } from './client';
import type {
  BatchProgress,
  BatchStatus,
  BatchSummary,
  HealthResponse,
  HistoryResponse,
  ResultsResponse,
  SettingsResponse,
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
