// TypeScript mirrors of the FastAPI response schemas (backend/app/schemas.py).
// Keep these in sync with the backend; the frontend never invents fields.

export type BatchStatus = 'PENDING' | 'PROCESSING' | 'COMPLETED' | 'FAILED';
export type Verdict = 'CONFORME' | 'NON_CONFORME' | 'A_VERIFIER';
export type Severity = 'NONE' | 'LOW' | 'MEDIUM' | 'HIGH';
export type ProgressStage = 'queued' | 'analyzing' | 'deciding' | 'completed' | 'failed';
export type GeminiMode = 'mock' | 'live' | 'unconfigured';

export interface BatchSummary {
  id: number;
  original_filename: string;
  status: BatchStatus;
  is_mock: boolean | null;
  created_at: string;
  completed_at: string | null;
  total_frames: number;
  processed_frames: number;
  total_products: number;
  inspected_products: number;
  conforming_count: number;
  non_conforming_count: number;
  verification_count: number;
  progress_percent: number;
  stage: ProgressStage;
  error_message: string | null;
  video_url: string | null;
  results_url: string;
  report_csv_url: string;
  report_json_url: string;
}

export interface BatchProgress {
  batch_id: number;
  status: BatchStatus;
  stage: ProgressStage;
  total_frames: number;
  processed_frames: number;
  progress_percent: number;
  total_products: number;
  inspected_products: number;
  is_mock: boolean | null;
  error_message: string | null;
}

export interface DefectScore {
  probability: number;
  confidence: number;
}

export interface ProductInspection {
  id: number;
  batch_id: number;
  track_id: number;
  frame_number: number;
  timestamp_seconds: number;
  crop_url: string | null;
  yolo_confidence: number;
  sharpness_score: number | null;
  visibility_score: number | null;
  verdict: Verdict;
  severity: Severity;
  defect_scores: Record<string, DefectScore>;
  detected_defects: string[];
  decision_reasons: string[];
  is_mock: boolean;
  decision_source: 'gemini' | 'fallback';
  gemini_error_code: string | null;
}

export interface ResultsResponse {
  batch: BatchSummary;
  products: ProductInspection[];
}

export interface HistoryResponse {
  items: BatchSummary[];
  total: number;
  page: number;
  limit: number;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  app: string;
  version: string;
  environment: string;
  timestamp: string;
  database: {
    status: 'ok' | 'error';
    engine: string;
    detail: string | null;
  };
  yolo: {
    available: boolean;
    installed: boolean;
    version: string | null;
    model: string;
    weights_present: boolean;
  };
  gemini: {
    mock_mode: boolean;
    api_key_configured: boolean;
    model: string;
    api_version: string;
    sdk_installed: boolean;
    sdk_version: string | null;
    mode: GeminiMode;
  };
}

export interface SettingsResponse {
  app_name: string;
  app_version: string;
  environment: string;
  gemini: {
    mock_mode: boolean;
    api_key_configured: boolean;
    model: string;
    api_version: string;
    mode: GeminiMode;
  };
  defect_non_conforme_threshold: number;
  defect_verifier_threshold: number;
  clarity_insufficient_threshold: number;
  default_thresholds: Record<string, number>;
  thresholds_overridden: boolean;
  inspection_zone_x_min: number;
  inspection_zone_x_max: number;
  yolo_model: string;
  yolo_confidence: number;
  max_missing_frames: number;
  min_crop_width: number;
  min_crop_height: number;
  min_crop_sharpness: number;
  max_upload_size_mb: number;
  allowed_video_extensions: string[];
}

export interface ErrorEnvelope {
  error: {
    code: string;
    message: string;
    details?: unknown;
  };
}
