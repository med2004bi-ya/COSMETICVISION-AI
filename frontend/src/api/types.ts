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

// ---------------------------------------------------------------------------
// Explainable AI (XAI) — mirrors backend/app/schemas.py Xai* models
// ---------------------------------------------------------------------------
export type XaiEvidenceKind = 'original' | 'annotated' | 'crop';

export interface XaiBBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface XaiCriterionResult {
  key: string;
  label: string;
  kind: string;
  available: boolean;
  probability: number | null;
  confidence: number | null;
  flagged: boolean;
  thresholds: Record<string, number>;
  result: string;
  result_label: string;
  threshold_comparison: string | null;
  score_interpretation: string | null;
  uncertainty_note: string;
  note: string;
}

export interface XaiDecisionReason {
  code: string;
  criterion: string | null;
  keys: string[];
  probability: number | null;
  maximum: number | null;
  threshold: number | null;
  raw: string;
  text_fr: string;
}

export interface XaiDecisionThresholds {
  defect_non_conforme: number | null;
  defect_verifier: number | null;
  clarity_insufficient: number | null;
  source: string;
  calibrated: boolean;
  legacy_reconstruction: boolean | null;
}

export interface XaiTraceStep {
  order: number;
  key: string;
  title: string;
  details: Record<string, unknown>;
}

export interface XaiDecisionTrace {
  schema_version: string;
  steps: XaiTraceStep[];
  generated_from: string;
  no_llm_generation: boolean;
}

export interface XaiEvidenceImage {
  kind: XaiEvidenceKind;
  available: boolean;
  image_url: string | null;
  reason: string | null;
  width: number | null;
  height: number | null;
  bbox: XaiBBox | null;
  note: string;
  used_as_decision_input: boolean | null;
  sent_to_gemini_api: boolean | null;
}

export interface XaiEvidenceImages {
  original: XaiEvidenceImage;
  annotated: XaiEvidenceImage;
  crop: XaiEvidenceImage;
}

export interface XaiFrameInfo {
  frame_number: number;
  timestamp_seconds: number;
  fps: number | null;
}

export interface XaiFrameSize {
  width: number | null;
  height: number | null;
}

export interface XaiQualityInformation {
  available: boolean;
  frame: XaiFrameInfo;
  frame_size: XaiFrameSize;
  yolo_confidence: number;
  sharpness_score: number | null;
  visibility_score: number | null;
  bbox: XaiBBox | null;
  bbox_note: string;
  crop_quality: Record<string, unknown> | null;
  reason: string | null;
  defect_localization_available: boolean;
}

export interface XaiModelInformation {
  decision_source: string;
  is_mock: boolean;
  mode: string;
  yolo_model: string;
  yolo_tracker: string;
  gemini_model: string;
  gemini_api_version: string | null;
  scores_calibrated: boolean;
  gemini_internal_reasoning_available: boolean;
  defect_localization_available: boolean;
  roles: Record<string, string>;
  simulation_note: string | null;
  mock_archetype: string | null;
}

export interface XaiGuardrails {
  scores_calibrated: boolean;
  is_causal_proof: boolean;
  gemini_internal_reasoning_available: boolean;
  defect_localization_available: boolean;
  yolo_bbox_localizes: 'bottle_only';
  text_generated_from: 'structured_results';
}

export interface ProductXaiResponse {
  batch_id: number;
  product_id: number;
  track_id: number;
  frame_number: number;
  timestamp_seconds: number;
  verdict: Verdict;
  severity: Severity;
  detected_defects: string[];
  explanation: string;
  criteria_results: XaiCriterionResult[];
  decision_reasons: XaiDecisionReason[];
  decision_thresholds: XaiDecisionThresholds;
  decision_trace: XaiDecisionTrace;
  evidence_images: XaiEvidenceImages;
  quality_information: XaiQualityInformation;
  model_information: XaiModelInformation;
  guardrails: XaiGuardrails;
  schema_version: string;
  xai_created_at: string | null;
  persisted: boolean;
  legacy: boolean;
  warnings: string[];
}

export interface XaiCriteriaResponse {
  batch_id: number;
  product_id: number;
  track_id: number;
  verdict: Verdict;
  severity: Severity;
  detected_defects: string[];
  criteria_results: XaiCriterionResult[];
  score_interpretation: string;
  persisted: boolean;
  legacy: boolean;
  warnings: string[];
}

export interface XaiEvidenceResponse {
  batch_id: number;
  product_id: number;
  track_id: number;
  evidence_images: XaiEvidenceImages;
  persisted: boolean;
  legacy: boolean;
  warnings: string[];
}

export interface XaiTraceResponse {
  batch_id: number;
  product_id: number;
  track_id: number;
  verdict: Verdict;
  severity: Severity;
  decision_thresholds: XaiDecisionThresholds;
  decision_reasons: XaiDecisionReason[];
  decision_trace: XaiDecisionTrace;
  schema_version: string;
  xai_created_at: string | null;
  persisted: boolean;
  legacy: boolean;
  warnings: string[];
}

// ---------------------------------------------------------------------------
// On-demand LIME XAI — mirrors backend/app/schemas.py Lime* models
// ---------------------------------------------------------------------------
export type LimeDirection = 'positive' | 'negative' | 'weak';
export type LimeImageKind = 'original' | 'segmentation' | 'heatmap' | 'overlay';
export type LimeJobStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';

export interface LimeParameters {
  num_perturbations: number;
  num_superpixels: number;
  seed: number;
  mask_mode: string;
  weak_threshold: number;
  jpeg_quality: number;
  compactness: number;
}

export interface LimeDefaults {
  default_perturbations: number;
  min_perturbations: number;
  max_perturbations: number;
  default_superpixels: number;
  min_superpixels: number;
  max_superpixels: number;
  default_seed: number;
  weak_threshold: number;
  mask_mode: string;
  jpeg_quality: number;
  compactness: number;
}

export interface LimeContribution {
  superpixel_id: number;
  rank: number;
  area_pixels: number;
  area_ratio: number;
  centroid_x: number;
  centroid_y: number;
  bbox: XaiBBox;
  contribution: number;
  contribution_points: number;
  direction: LimeDirection;
}

export interface LimeImage {
  kind: LimeImageKind;
  available: boolean;
  image_url: string | null;
  width: number | null;
  height: number | null;
}

export interface LimeImages {
  original: LimeImage;
  segmentation: LimeImage;
  heatmap: LimeImage;
  overlay: LimeImage;
}

export interface LimePerturbationSummary {
  requested_perturbations: number;
  requested_superpixels: number;
  actual_superpixels: number;
  unique_masks_evaluated: number;
  api_calls_successful: number;
  api_calls_attempted: number;
  retries: number;
  cache_hits: number;
  tokens: Record<string, number> | null;
  duration_ms: number;
  api_latency_ms_avg: number | null;
  api_latency_ms_max: number | null;
  reference_probability: number | null;
  reference_score_points: number | null;
  all_masked_probability: number | null;
  all_masked_score_points: number | null;
  all_masked_delta_points: number | null;
  min_probability: number | null;
  max_probability: number | null;
  mean_probability: number | null;
  std_probability: number | null;
  min_score_points: number | null;
  max_score_points: number | null;
  mean_score_points: number | null;
  std_score_points: number | null;
  changed_count: number;
  changed_threshold_points: number;
  clarity_mean_probability: number | null;
  clarity_max_probability: number | null;
  score_delta_vs_stored_points: number | null;
}

export interface LimeModelInformation {
  gemini_model: string;
  gemini_api_version: string | null;
  gemini_mode: string;
  is_mock: boolean;
  simulated: boolean;
  prompt_reused: boolean;
  shared_context_reused: boolean;
  questions_count: number;
  image_resolution: string;
  score_target: string;
  score_display: string;
  scores_calibrated: boolean;
  lime_version: string | null;
  skimage_version: string | null;
  segmentation: string;
  mask_mode: string;
  image_encoding: string;
  jpeg_quality: number;
  actual_superpixels: number;
  criterion_label: string;
  criteria_available: string[];
}

export interface LimeGuardrails {
  scores_calibrated: boolean;
  is_causal_proof: boolean;
  defect_localization_available: boolean;
  influential_regions_are_certain_localization: boolean;
  gemini_internal_reasoning_available: boolean;
  perturbation_analysis: 'local_occlusion_sensitivity';
}

export type LimeFidelityLevel = 'low' | 'moderate' | 'good' | 'unavailable';

export interface LimePlainRegion {
  superpixel_id: number;
  rank: number;
  contribution_points: number;
  direction: LimeDirection;
  simple_effect: string;
  position_label: string;
  position_available: boolean;
}

export interface LimeFidelity {
  level: LimeFidelityLevel;
  label: string;
  description: string;
  r2: number | null;
  is_warning: boolean;
}

export interface LimeNarrativeWarning {
  code: string;
  severity: 'warning' | 'info';
  message: string;
}

export interface LimeNarrativeThresholds {
  r2_low: number;
  r2_good: number;
  min_perturbations: number;
  recommended_perturbations: number;
  min_superpixels: number;
  recommended_superpixels_min: number;
  recommended_superpixels_max: number;
}

export interface LimePlainLanguage {
  summary: string;
  interpretation: string;
  top_regions: LimePlainRegion[];
  fidelity: LimeFidelity;
  warnings: LimeNarrativeWarning[];
  limitations: string[];
  thresholds: LimeNarrativeThresholds;
}

export interface LimeExplanation {
  id: number;
  batch_id: number;
  product_id: number;
  track_id: number;
  criterion: string;
  criterion_label: string;
  stored_probability: number | null;
  stored_score_points: number | null;
  reference_probability: number;
  reference_score_points: number;
  local_pred_probability: number;
  local_pred_score_points: number;
  intercept_probability: number;
  intercept_score_points: number;
  local_model_r2: number;
  contributions: LimeContribution[];
  top_regions: LimeContribution[];
  perturbation_summary: LimePerturbationSummary;
  parameters: LimeParameters;
  model_information: LimeModelInformation;
  images: LimeImages;
  stability: Record<string, unknown> | null;
  caveats: string[];
  guardrails: LimeGuardrails;
  plain_language?: LimePlainLanguage | null;
  schema_version: string;
  created_at: string;
}

export interface LimeExplanationSummary {
  id: number;
  criterion: string;
  criterion_label: string;
  created_at: string;
  parameters: LimeParameters;
  stored_score_points: number | null;
  reference_score_points: number;
  local_model_r2: number;
  api_calls_successful: number;
  duration_ms: number;
  heatmap_url: string | null;
  top_region_superpixel_id: number | null;
  top_region_direction: LimeDirection | null;
  top_region_contribution_points: number | null;
  is_live: boolean;
}

export interface LimeJobError {
  code: string;
  message: string;
}

export interface LimeJob {
  job_id: string;
  batch_id: number;
  product_id: number;
  track_id: number;
  criterion: string;
  criterion_label: string;
  status: LimeJobStatus;
  phase: string;
  completed: number;
  total: number;
  progress_percent: number;
  parameters: LimeParameters;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  error: LimeJobError | null;
  explanation_id: number | null;
  explanation: LimeExplanation | null;
}

export interface LimeJobCreateRequest {
  criterion?: string;
  num_perturbations?: number;
  num_superpixels?: number;
  seed?: number;
  force?: boolean;
}

export interface LimeJobStartResponse {
  job_id: string | null;
  status: LimeJobStatus;
  cached: boolean;
  job: LimeJob | null;
  explanation: LimeExplanation | null;
}

export interface LimeStatusResponse {
  batch_id: number;
  product_id: number;
  track_id: number;
  available: boolean;
  reason: string | null;
  message: string | null;
  gemini_mode: string;
  gemini_model: string;
  supported_criteria: string[];
  ui_criteria: string[];
  defaults: LimeDefaults;
  active_job: LimeJob | null;
  explanations: LimeExplanationSummary[];
  stored_scores: Record<string, number>;
}
