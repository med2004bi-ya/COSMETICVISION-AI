# CosmeticVision AI

Professional AI-powered industrial visual quality inspection platform for cosmetic
plastic bottles moving on a conveyor belt.

- **Computer vision:** pretrained Ultralytics YOLOv8n (COCO class `bottle`, id 39) + ByteTrack tracking. YOLO locates bottles only; it never claims to detect defects.
- **AI decisions:** Google Gemini Decisions API (`gemini-decision-1`, `v1beta`) through the official `google-genai` SDK. One batched request per finalized bottle, using only its best selected crop.
- **Verdicts:** `CONFORME`, `NON_CONFORME`, `A_VERIFIER`.
- **Mock mode:** `GEMINI_MOCK_MODE=true` produces clearly labelled `SIMULATED` results without calling Gemini.
- **Explainable AI (XAI):** each inspected product gets a persisted, deterministic French justification and decision trace (image → criteria → available scores → rules → verdict → justification), evidence images (original, YOLO-bottle-annotated frame, crop), the 7 criteria results, threshold snapshot and model/quality information. On demand only, a separate LIME layer explains local superpixel contributions to any of the 7 Gemini criterion scores (six defects + image clarity), using the same Gemini model, prompt and questions; the UI offers a criterion selector and a comparative view, each criterion keeping its own regression and heatmap. A deterministic French plain-language layer, computed at read time without any new Gemini call, adds a simple summary, the most influential regions, readable visualizations with a visible legend, a detailed contributions table and collapsible technical details. Neither layer claims certain defect localization or Gemini internal reasoning; the YOLO box localizes the bottle only. See [`docs/lime.md`](docs/lime.md).

> Project status: **Phases 1–7 complete** (backend foundation + Gemini Decisions service + computer vision pipeline + inspection pipeline integration + FastAPI endpoints + React dashboard + frontend pages connected to real endpoints with no hardcoded production metrics), annotated videos are now H.264 / `yuv420p` MP4 (`+faststart`) that play inline in Chrome, Edge and Firefox, and the Explainable AI (XAI) backend + product-detail tab are implemented. Later phases add end-to-end tests and final documentation.

## Architecture (target)

```
Video Upload -> OpenCV reader -> YOLOv8n + ByteTrack -> best crop selection
     -> Gemini Decisions API (1 request / bottle) -> decision engine
     -> SQLite (+ deterministic XAI explanation, trace and evidence)
     -> annotated video -> FastAPI -> React dashboard (Synthèse + XAI tab)
```

## Project structure

```
vision/
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI app, CORS, error handlers, lifespan, routers
│   │   ├── config.py          # Pydantic settings (thresholds, Gemini, CV, storage)
│   │   ├── database.py        # SQLAlchemy engine/session/init
│   │   ├── models.py          # InspectionBatch, ProductInspection
│   │   ├── schemas.py         # Pydantic API schemas (health, inspections, reports, settings)
│   │   ├── errors.py          # APIError -> shared {"error": {...}} envelope
│   │   ├── dependencies.py    # shared FastAPI dependencies (settings, job manager)
│   │   ├── api_helpers.py     # ORM -> safe API payloads, progress, storage path guard
│   │   ├── logging_config.py
│   │   ├── routers/
│   │   │   ├── health.py       # GET /api/health
│   │   │   ├── inspections.py  # upload, status, progress, results, video, crop, reports
│   │   │   ├── xai.py          # Explainable AI views, criteria, evidence images, decision trace
│   │   │   ├── lime.py         # On-demand LIME availability, jobs, cached explanations, PNG artifacts
│   │   │   ├── history.py      # GET /api/history
│   │   │   └── settings.py     # GET/POST /api/settings
│   │   └── services/
│   │       ├── questions.py        # 7 batched Decisions API questions (6 defects + clarity)
│   │       ├── rate_limiter.py     # minimum delay between Gemini requests
│   │       ├── gemini_decision.py  # GeminiDecisionService (live + mock, retries, parsing)
│   │       ├── decision_engine.py  # thresholds -> CONFORME / NON_CONFORME / A_VERIFIER
│   │       ├── bottle_tracker.py   # YOLOv8n loader + ByteTrack (COCO class 39 bottle only)
│   │       ├── best_crop.py        # crop quality scoring + best acceptable crop selection
│   │       ├── annotator.py        # OpenCV annotation (zone, boxes, HUD)
│   │       ├── video_analyzer.py   # video loop, track finalization, crop saving, annotated MP4
│   │       ├── video_transcoder.py # FFmpeg discovery, H.264/yuv420p/+faststart conversion + validation
│   │       ├── inspection_pipeline.py  # CV -> Gemini -> decision engine -> SQLite (Phase 4)
│   │       ├── explanation_generator.py # deterministic French XAI justification + criteria results
│   │       ├── xai_service.py      # XAI payloads, trace, evidence metadata, legacy reconstruction
│   │       ├── gemini_evaluator.py # Live-only Gemini evaluator reused by LIME (same prompt/questions)
│   │       ├── lime_explainer.py   # SLIC superpixels, masks, LIME local fit, PNG rendering
│   │       ├── lime_explanation_service.py # Deterministic French plain-language LIME narrative
│   │       ├── lime_evaluation.py  # Offline stability metrics for repeated LIME runs
│   │       ├── lime_service.py     # LIME availability, cache, jobs, cancellation, persistence
│   │       ├── job_manager.py      # background worker queue, cached pipeline, startup recovery
│   │       ├── reporting.py        # CSV / JSON report builders
│   │       └── settings_store.py   # runtime threshold overrides (storage JSON, no secrets)
│   ├── scripts/generate_sample_video.py  # builds samples/sample_conveyor.mp4
│   ├── scripts/convert_annotated_videos.py  # migrates legacy mp4v annotated videos to H.264
│   ├── scripts/run_lime_experiments.py  # explicit live LIME stability experiment (isolated temp storage)
│   ├── samples/               # test clip + attributed source photos (see samples/README.md)
│   ├── yolov8n.pt             # pretrained YOLOv8n weights (gitignored)
│   ├── tests/                 # pytest suite (isolated temp storage, mock mode)
│   ├── requirements.txt
│   ├── pytest.ini
│   ├── .env.example           # template (no secrets)
│   └── .env                   # local secrets, gitignored
├── frontend/                  # React 19 + TypeScript + Vite dashboard (Phases 6–7)
│   ├── index.html
│   ├── vite.config.ts         # dev proxy /api -> http://127.0.0.1:8000, esbuild JSX
│   ├── tsconfig.json
│   ├── package.json           # scripts: dev, build, preview, typecheck, test
│   ├── .env.example           # VITE_API_BASE_URL / VITE_DEV_PROXY_TARGET (never a Gemini key)
│   ├── public/favicon.svg
│   ├── src/
│   │   ├── main.tsx, App.tsx  # entry point + hash-route switch
│   │   ├── styles.css         # dark theme, no external CSS/font dependency
│   │   ├── api/               # types.ts (backend schemas), client.ts (fetch/XHR), endpoints.ts
│   │   ├── lib/               # format, labels (French), router, thresholds, inspections, xai helpers
│   │   ├── state/AppContext.tsx  # settings + health shared state (health refresh every 30 s)
│   │   ├── hooks/useHashRoute.ts
│   │   ├── components/        # Layout, Badges, ProgressBar, States, StatCard, ScoreBars,
│   │   │                      # ProductCard, ProductDetail (Synthèse/XAI tabs), XaiPanel, UploadDropzone
│   │   │                      # and components/lime/ (LimePanel, LimeSummary, LimeInfluentialRegions,
│   │   │                      # LimeVisualizations, LimeTechnicalDetails, lime.types)
│   │   └── pages/             # DashboardPage, UploadPage, InspectionPage, HistoryPage, SettingsPage
│   └── tests/                 # node --test unit tests (format, labels, router, thresholds, inspections)
├── storage/                   # runtime data: uploads/, outputs/, crops/, SQLite DB (gitignored)
├── .gitignore
└── README.md
```

## Prerequisites

- Windows with PowerShell
- Python 3.11+ (validated on Python 3.14 with all dependencies installed)
- Node.js 20+ for the frontend (validated on Node 24.12 / npm 11.6)

## Backend setup

```powershell
cd C:\Users\DELL\Desktop\vision\backend

# 1. (First time only) install dependencies if they are missing
python -m pip install -r requirements.txt

# 2. Create your local environment file
Copy-Item .env.example .env
# then edit .env (set GEMINI_API_KEY=... and keep GEMINI_MOCK_MODE=true for now)
```

`GEMINI_API_KEY` is stored only in `backend/.env` (gitignored) and is never returned by any endpoint or exposed to the frontend.

## Run the backend

```powershell
cd C:\Users\DELL\Desktop\vision\backend
python -m uvicorn app.main:app --reload --port 8000
```

- Health: http://127.0.0.1:8000/api/health
- Swagger UI: http://127.0.0.1:8000/docs

Quick upload test from PowerShell once the server is running:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/inspections" -F "file=@C:\Users\DELL\Desktop\vision\backend\samples\sample_conveyor.mp4"
# then poll (replace 1 with the returned id):
curl.exe "http://127.0.0.1:8000/api/inspections/1/progress"
curl.exe "http://127.0.0.1:8000/api/inspections/1/results"
```

## Run the frontend (Phases 6–7)

Keep the backend running (see above), then in a second PowerShell window:

```powershell
cd C:\Users\DELL\Desktop\vision\frontend

# 1. (First time only) install the small dependency set (react, react-dom, vite, typescript, @types/*)
npm.cmd install --no-audit --no-fund

# 2. Start the Vite dev server
npm.cmd run dev
```

- Dashboard: http://localhost:5173 (also reachable at http://127.0.0.1:5173)
- The dev server proxies `/api/*` to `http://127.0.0.1:8000` (override with the `VITE_DEV_PROXY_TARGET` environment variable before `npm.cmd run dev`). The backend already allows both `http://localhost:5173` and `http://127.0.0.1:5173` through `CORS_ORIGINS`.
- No `.env` file is needed for the frontend. `frontend/.env.example` documents the optional `VITE_API_BASE_URL` (default `/api`) and `VITE_DEV_PROXY_TARGET` variables. **Never put `GEMINI_API_KEY` in the frontend**: the key stays in `backend/.env` and the UI only shows the non-secret Gemini mode returned by `GET /api/settings`.

Other frontend scripts (run from `frontend/`):

```powershell
npm.cmd run typecheck   # tsc --noEmit
npm.cmd test            # node --test tests/*.test.ts (pure helpers, no browser needed)
npm.cmd run build       # tsc --noEmit && vite build -> dist/
npm.cmd run preview     # serve the production build on http://localhost:4173
```

## Run the tests

Backend:

```powershell
cd C:\Users\DELL\Desktop\vision\backend
python -m pytest
```

Frontend (Node 24 runs the TypeScript test files directly through built-in type stripping):

```powershell
cd C:\Users\DELL\Desktop\vision\frontend
npm.cmd test
```

Tests use a temporary storage folder, force `GEMINI_MOCK_MODE=true` and an empty API key, and never call Gemini or modify real data. Most CV tests use a fake tracker; `tests/test_sample_video_integration.py` additionally runs the real YOLOv8n + ByteTrack pipeline on `backend/samples/sample_conveyor.mp4` (skipped automatically if `backend/yolov8n.pt` is missing; takes roughly 15-20 s on CPU). `tests/test_inspection_pipeline.py` covers batch/product persistence and every fallback with a fake analyzer and fake decision service; `tests/test_pipeline_integration.py` runs the complete Phase 4 pipeline on the same sample video in mock mode (also skipped if the weights or sample video are missing). Phase 5 API tests (`tests/test_api_inspections.py`, `tests/test_api_settings.py`, `tests/test_job_manager.py`) use fake analyzers/decision services and an inline or real background job manager, so they stay fast and never load YOLO. LIME tests (`tests/test_lime_explainer.py`, `tests/test_lime_service.py`, `tests/test_lime_narrative.py`, `tests/test_api_lime.py`, `tests/test_lime_evaluation.py`) use a fake image evaluator and fake SDK client, and construct live-like settings without ever contacting Gemini. The plain-language narrative tests cover all 7 criteria, fidelity/perturbation/superpixel thresholds, weak-only contributions, missing coordinates, empty contributions and the absence of Gemini/network imports in the narration service.

## Configuration (backend/.env)

| Variable | Default | Purpose |
|---|---|---|
| `STORAGE_DIR` | `<project>/storage` | Uploads, outputs, crops, XAI evidence and SQLite database |
| `DATABASE_URL` | SQLite in `STORAGE_DIR` | Optional SQLAlchemy URL override |
| `MAX_UPLOAD_SIZE_MB` | `200` | Upload size limit |
| `ALLOWED_VIDEO_EXTENSIONS` | `mp4,avi,mov,mkv,webm` | Accepted video formats |
| `GEMINI_API_KEY` | empty | Backend-only secret |
| `GEMINI_MODEL` | `gemini-decision-1` | Gemini Decision model |
| `GEMINI_API_VERSION` | `v1beta` | API version |
| `GEMINI_MOCK_MODE` | `true` | Simulated decisions, no API calls |
| `GEMINI_REQUEST_DELAY` | `0.5` | Minimum seconds between requests |
| `GEMINI_TIMEOUT_SECONDS` | `30` | Per-request timeout |
| `GEMINI_MAX_RETRIES` | `3` | Retries on 429 / transient errors |
| `GEMINI_BACKOFF_BASE_SECONDS` | `2.0` | Exponential backoff base (`base * 2^attempt`) |
| `GEMINI_MAX_BACKOFF_SECONDS` | `30.0` | Upper bound for any retry wait (also caps Retry-After) |
| `DEFECT_NON_CONFORME_THRESHOLD` | `0.75` | Defect probability => NON CONFORME |
| `DEFECT_VERIFIER_THRESHOLD` | `0.35` | Defect probability => A VERIFIER |
| `CLARITY_INSUFFICIENT_THRESHOLD` | `0.50` | Clarity probability => A VERIFIER |
| `YOLO_MODEL_PATH` | `yolov8n.pt` | Pretrained weights (relative to `backend/`) |
| `YOLO_CONFIDENCE` | `0.35` | Detection confidence threshold |
| `YOLO_TRACKER` | `bytetrack.yaml` | Ultralytics tracker config |
| `MAX_MISSING_FRAMES` | `15` | Frames without detection before a track is finalized |
| `INSPECTION_ZONE_X_MIN` / `_MAX` | `0.35` / `0.65` | Central inspection zone (fraction of frame width) |
| `MIN_CROP_WIDTH` / `MIN_CROP_HEIGHT` | `64` / `64` | Minimum crop resolution |
| `MIN_CROP_SHARPNESS` | `15.0` | Minimum Laplacian variance |
| `LIME_DEFAULT_PERTURBATIONS` / `_MIN_` / `_MAX_` | `40` / `20` / `100` | On-demand LIME perturbation count (UI prototype range 30–50; project minimum 20, recommended 40) |
| `LIME_DEFAULT_SUPERPIXELS` / `_MIN_` / `_MAX_` | `8` / `4` / `20` | SLIC superpixels requested (actual count may be lower; project minimum 4, recommended 8–12) |
| `LIME_R2_LOW_THRESHOLD` / `LIME_R2_GOOD_THRESHOLD` | `0.50` / `0.75` | Indicative project R² thresholds for plain-language fidelity levels |
| `LIME_RECOMMENDED_MIN_SUPERPIXELS` / `LIME_RECOMMENDED_MAX_SUPERPIXELS` | `8` / `12` | Indicative project superpixel range used for warnings |
| `LIME_DEFAULT_SEED` | `42` | Reproducible LIME mask sampling seed |
| `LIME_WEAK_CONTRIBUTION_THRESHOLD` | `0.01` | Weak contribution threshold in probability units (1 point) |
| `LIME_MASK_MODE` | `mean` | Hidden-superpixel replacement: `mean`, `black` or `gray` |
| `LIME_JPEG_QUALITY` | `95` | JPEG quality for perturbed images |
| `LIME_COMPACTNESS` | `10.0` | SLIC compactness |
| `LIME_MAX_RETRIES` | `1` | Bounded retries per perturbed image |
| `LIME_MAX_CONCURRENT_REQUESTS` | `1` | LIME Gemini concurrency limit |
| `CORS_ORIGINS` | `http://localhost:5173,...` | Allowed frontend origins |

## Gemini Decisions service (Phase 2)

- SDK path verified against the installed `google-genai 3.6.1`: `client.decisions.create(model="gemini-decision-1", input=[text, image], questions={...})` on API version `v1beta`. Answers are read from `response.answers[key].noul` (P(true)) and `.confidence`; usage from `response.usage`.
- **One request per bottle**: one selected crop (base64 JPEG/PNG block) + one text block + all 7 `noul` questions (scratches/cracks, deformation, cap/closure, label damage, stains, leakage, image clarity insufficient). One answer per question; multiple simultaneous defects are preserved.
- **Retries**: SDK-level retries are disabled (`retry_options={"attempts": 1}`); the service applies its own minimum request delay, sequential lock, and bounded exponential backoff (HTTP 429, 408, 5xx, timeouts, network errors). Retries never exceed `GEMINI_MAX_RETRIES`; Retry-After headers are honoured within `GEMINI_MAX_BACKOFF_SECONDS`.
- **Error mapping**: `quota_exceeded`, `auth_error`, `timeout`, `network_error`, `server/api_error`, `safety_blocked`, `invalid_response`/`missing_answer`, `crop_unavailable`, `not_configured`. Messages are sanitised (API key never included).
- **Mock mode** (`GEMINI_MOCK_MODE=true`): no client is created or called; results are deterministic per track id, labelled `SIMULATED` (`is_mock=true`, `raw.simulated=true`).
- **Decision engine**: missing/invalid answers or insufficient clarity => `A_VERIFIER`; defect >= 0.75 => `NON_CONFORME`; defect >= 0.35 => `A_VERIFIER`; otherwise `CONFORME`. Any API failure is converted by the inspection pipeline into `A_VERIFIER`, never `CONFORME`.

## Computer vision pipeline (Phase 3)

Implemented in `backend/app/services/{bottle_tracker,best_crop,annotator,video_analyzer}.py`. **No Gemini calls** are made in this stage.

- **Model:** pretrained `yolov8n.pt` (Ultralytics 8.4.x), COCO class `39` (`bottle`) only. YOLO locates bottles; it does not detect defects. Weights are loaded lazily; if `backend/yolov8n.pt` is absent the service raises a clear error. Download: `Invoke-WebRequest -Uri "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt" -OutFile "backend\yolov8n.pt"`.
- **Tracking:** `model.track(frame, persist=True, classes=[39], conf=YOLO_CONFIDENCE, tracker=YOLO_TRACKER, verbose=False)` with ByteTrack (`lap` is required and listed in `requirements.txt`). Tracker state is reset before every video, so ids restart cleanly.
- **Best-crop scoring** (all components normalised to `[0, 1]`):
  - sharpness `0.45` — Laplacian variance on grayscale crop `/ 400`
  - area `0.20` — bbox area / frame area `/ 0.08` (saturates at 1)
  - visibility `0.15` — fraction of the bbox inside the frame
  - edge distance `0.10` — bbox-centre distance to nearest frame border `/ (min(frame_w, frame_h)/2)`
  - detection confidence `0.10` — YOLO confidence
  - Hard gates (never selected if failed): width >= `MIN_CROP_WIDTH`, height >= `MIN_CROP_HEIGHT`, Laplacian variance >= `MIN_CROP_SHARPNESS`, bbox visibility >= 0.98 (no cut-off bottle). Tracks with no acceptable candidate keep `best_crop = None` (Phase 4 marks them `A_VERIFIER`).
  - Up to 5 best candidates are retained in memory per track; the highest-scoring acceptable one (earliest frame on ties) is chosen at finalization.
- **Track finalization** (exactly once per track id; later re-emissions are ignored):
  1. `inspection_zone_passed` — bbox centre visited the central band `[INSPECTION_ZONE_X_MIN, INSPECTION_ZONE_X_MAX] * frame_width` and then left it (a single-frame jump across the zone also counts);
  2. `missing_frames` — track not detected for `MAX_MISSING_FRAMES` consecutive frames;
  3. `video_end` — still active when the video ends.
- **Outputs:** `VideoAnalyzer.analyze_video(video_path, annotated_output_path=..., crop_output_dir=..., progress_callback=...)` returns `VideoAnalysisResult` (fps, size, processed frames, detections total, unique tracks, finalization counts, `FinalizedTrack` list with selected-crop metadata/frame number/timestamp/quality/crop path). Best crops are saved as JPEG `track_<id>.jpg`. OpenCV writes the annotated video to a temporary `mp4v` intermediate (zone band, track boxes `#id`, confidence, `Q:` quality, `DONE`, HUD), then FFmpeg (`imageio-ffmpeg` bundle, system `ffmpeg`, or `FFMPEG_BINARY`) converts it to H.264 / `yuv420p` / `+faststart`; the output is validated (codec `h264`, pixel format `yuv420p`, positive duration, non-zero size) before replacing the intermediate. If FFmpeg is missing or the conversion fails, the batch fails with `ffmpeg_unavailable` / `video_transcode_failed` and no `mp4v` file is published.
- **Sample video:** `backend/samples/sample_conveyor.mp4` (960x540, 15 fps, 160 frames, four bottles crossing the zone) is generated by `python scripts\generate_sample_video.py` and used by the real-model integration test. See `backend/samples/README.md` for source photo attribution.
- **Verified on the sample video:** 4 unique tracks, all finalized by `inspection_zone_passed`, all with acceptable best crops selected inside the zone, 160-frame annotated MP4 readable with the original dimensions/fps; re-running on the same analyzer produces identical track ids (ByteTrack reset works).

## Inspection pipeline (Phase 4)

`backend/app/services/inspection_pipeline.py` connects the CV pipeline, the Gemini decision service and SQLite. It is independent of FastAPI; Phase 5 executes it from a background worker.

- **Batch lifecycle:** `InspectionPipeline.create_batch(video_path, original_filename)` registers a `PENDING` batch; `process_batch(batch_id)` sets it to `PROCESSING` and finally `COMPLETED` (or `FAILED` with a sanitised `error_message`). `batch.is_mock` records the Gemini mode used for the batch.
- **One product per finalized track:** each finalized bottle becomes one `ProductInspection` row (unique `(batch_id, track_id)`). The batch counters (`total_products`, `inspected_products`, `conforming_count`, `non_conforming_count`, `verification_count`) are updated after each product and are protected by the database check constraints.
- **Per-bottle decision:**
  - acceptable best crop -> exactly one `GeminiDecisionService.analyze_crop(crop, track_id=...)` call -> decision engine -> `CONFORME` / `NON_CONFORME` / `A_VERIFIER`; scores go to `defect_scores` and the sanitised Gemini metadata + decision summary go to `gemini_response`;
  - no acceptable crop (or missing crop file) -> no Gemini call; stored `A_VERIFIER` with reason `no_acceptable_crop` / `crop_file_missing`;
  - Gemini API error (quota, timeout, auth, unconfigured key, invalid response, ...) -> stored `A_VERIFIER` with the sanitised error code/message; the batch still completes, and the failure is never stored as `CONFORME`.
  - Mock-mode decisions are stored with `is_mock=true` and `gemini_response.simulated=true` (note contains `SIMULATED`); fallback products have `is_mock=false` and a `skipped`/`error` block in `gemini_response`.
- **Outputs:** best crops are saved under `STORAGE_DIR/crops/batch_<id>/track_<track_id>.jpg`; the annotated video is written under `STORAGE_DIR/outputs/batch_<id>/annotated.mp4` as H.264 / `yuv420p` MP4 with `moov` before `mdat` (`+faststart`). Paths are stored relative to `STORAGE_DIR` when they are inside storage.
- **Progress:** the analyzer's per-frame callback updates `total_frames` / `processed_frames` every 10 frames and on the final frame; an optional external `progress_callback(processed, total)` is forwarded.
- **Sequential execution:** a module-level lock serialises `process_batch` calls (even across pipeline instances), protecting the shared YOLO/ByteTrack state and the Gemini rate limiter in the CPU MVP.
- **Reprocessing:** calling `process_batch` on an already completed (or partially processed) batch raises `batch_already_processed` unless `allow_reprocess=True`, which first clears that batch's stored products and output files.
- **Verified on the sample video (mock mode, no API call):** 4 finalized tracks -> 4 persisted products (2 `NON_CONFORME`, 2 `A_VERIFIER`), 4 crop files, 160-frame annotated MP4, all decisions labelled `SIMULATED`. A single live Gemini call through the same pipeline on a saved crop returned `CONFORME` with 1 attempt and stored the live metadata and scores.

## API endpoints and background processing (Phase 5)

- **Upload:** `POST /api/inspections` accepts `multipart/form-data` with field `file`. The extension must be in `ALLOWED_VIDEO_EXTENSIONS` (415 otherwise) and the size is limited to `MAX_UPLOAD_SIZE_MB` (413). The file is streamed to `STORAGE_DIR/uploads/upload_<uuid>.<ext>`; the original filename is sanitised and stored for display only. A `PENDING` batch is created and queued, and the endpoint returns **HTTP 202** immediately with the batch summary.
- **Background worker:** `InspectionJobManager` runs one worker thread and processes batches sequentially through `InspectionPipeline.process_batch` (the cached pipeline is rebuilt when thresholds change, so YOLO weights stay loaded between batches). Pipeline failures are logged and reflected in the batch row (`FAILED` + sanitised `error_message`). The queue is in memory: at startup, batches left `PENDING`/`PROCESSING` by a previous process are marked `FAILED` with `interrupted: ...`.
- **Progress polling:** `GET /api/inspections/{batch_id}/progress` returns `stage` (`queued`, `analyzing`, `deciding`, `completed`, `failed`), `processed_frames`/`total_frames`, `progress_percent` (capped at 99% while Gemini decisions are still running, 100% when `COMPLETED`), product counts, `is_mock` and `error_message`.
- **Results:** `GET /api/inspections/{batch_id}/results` returns the batch summary plus products ordered by insertion (track order). Each product exposes `verdict`, `severity`, all 7 `defect_scores` (`probability`/`confidence`), `detected_defects`, `decision_reasons`, `decision_source` (`gemini` or `fallback`), `gemini_error_code`, `is_mock` and a `crop_url` (null when no acceptable crop). Results are available for any existing batch (possibly partial while processing); raw Gemini payloads and storage paths are never returned.
- **Outputs:** the annotated video is served inline from `/api/inspections/{batch_id}/video` as `video/mp4` with `Accept-Ranges: bytes`; HTTP Range requests return `206 Partial Content` + `Content-Range` (used by `<video>` for seeking/timeline scrubbing). Each crop from `/api/inspections/{batch_id}/products/{track_id}/crop`. Both require the batch to exist; the video also requires `COMPLETED` and an existing non-empty file (`404 video_not_available` otherwise, so an absent or incomplete file is never served). Stored paths are resolved inside `STORAGE_DIR` only (path-traversal guard).
- **Reports (COMPLETED batches only, 409 otherwise):** CSV (`text/csv`, UTF-8 BOM, `Content-Disposition: attachment`, 31 columns: batch/product metadata, verdict, reasons, metrics and 7 x probability/confidence; text cells are protected against spreadsheet formula injection) and JSON (`generated_at`, `batch`, `products`). Verdicts stay in their French codes.
- **History:** `GET /api/history?page=1&limit=20&status=...` returns newest-first batches, `total`, `page`, `limit`.
- **Settings:** `GET /api/settings` returns the effective non-secret configuration and Gemini mode (`mock` / `live` / `unconfigured`, plus `api_key_configured` only). `POST /api/settings` updates only `defect_non_conforme_threshold`, `defect_verifier_threshold` and `clarity_insufficient_threshold` (each 0..1, verifier <= non-conforming, merged with existing values) or `{"reset": true}`. Overrides are persisted in `STORAGE_DIR/runtime_settings.json`; unknown fields (including any attempt to send an API key) are rejected. Past batches are not re-evaluated.
- **Verified live on uvicorn (mock mode, temporary storage):** health `ok`; upload of `samples/sample_conveyor.mp4` returned 202 `PENDING`, progress advanced 0 -> 6.2 -> ... -> 99 -> 100, batch completed in ~15 s with 4 products (2 `NON_CONFORME`, 2 `A_VERIFIER`, all `is_mock=true`), crop JPEG, 160-frame annotated MP4, 31-column CSV, JSON report, history and settings update/reject/reset all worked; no API key appeared in any response or the uvicorn log.

## Frontend dashboard (Phases 6–7)

`frontend/` is a React 19 + TypeScript + Vite single-page dashboard that consumes only the Phase 5 REST API. All UI copy is in French; verdict codes stay `CONFORME`, `NON_CONFORME`, `A_VERIFIER`. Phase 7 audited and polished the five pages so that every displayed metric, threshold and upload limit comes from the backend — there are no hardcoded fallback values presented as live data.

- **Stack:** React 19.2.5, TypeScript 5.9.3, Vite 7.3.8. No router library (a small custom hash router: `#/`, `#/upload`, `#/history?status=...`, `#/settings`, `#/inspections/:id`), no chart library (CSS/SVG bars and counters), no CSS framework and no external fonts; `@vitejs/plugin-react` is not used (Vite's built-in esbuild compiles JSX with `jsx: "automatic"`).
- **API layer (`src/api/`):** `types.ts` mirrors the backend Pydantic schemas (including the XAI responses); `client.ts` wraps `fetch` (JSON endpoints, `ApiError` from the `{"error": {...}}` envelope, `assetUrl` for video/crop/evidence URLs, `AbortSignal` support) and XHR for `POST /api/inspections` so the upload shows real progress and can be cancelled; `endpoints.ts` exposes `getHealth`, `getSettings`, `updateSettings`, `getHistory`, `getInspection`, `getProgress`, `getResults`, `getProductXai` (plus criteria/evidence/trace). Relative URLs (`/api/...`) are resolved against `VITE_API_BASE_URL` (default `/api`).
- **Pages:**
  - **Tableau de bord (`#/`)** — KPI cards (inspections, inspected bottles, conformity rate, non-conforming, to verify), verdict distribution bar, recent inspections table, system/Gemini/health panel. Aggregates the newest 100 batches from `GET /api/history` (the UI states the calculation window, e.g. "Calculé sur les 2 dernières inspections (sur 150)"); auto-refreshes every 2.5 s while a batch is `PENDING`/`PROCESSING`. When the history request fails or is loading, the KPI cards show `—` ("Données indisponibles" / "Chargement…") instead of a misleading `0`.
  - **Nouvelle inspection (`#/upload`)** — drag-and-drop or file picker limited to `allowed_video_extensions` and `max_upload_size_mb` returned by `GET /api/settings`, client-side format/size checks against those values only, upload progress bar with cancel, then redirect to the new inspection page (`202` response). If settings could not be loaded, no default formats/size are shown: the dropzone hint says the file is validated by the backend on upload, and the "Seuils actuels" line is hidden.
  - **Inspection (`#/inspections/:id`)** — polls `GET .../progress` every 1 s (1.5 s while queued) and shows the stage stepper (`queued` → `analyzing` → `deciding` → `completed`), frame counters and a progress bar, then switches to results: mock-mode notice, verdict counters, annotated video (`<video controls playsInline preload="metadata">` reading the API endpoint, with "Ouvrir dans un nouvel onglet" and "Télécharger" links; a generic playback-failure notice is shown only if the browser actually fires an error), CSV/JSON report links, verdict filter chips, free-text search (track, defect, reasons) and a responsive product grid with crop thumbnails. Clicking a product opens a modal with two tabs, **Synthèse** and **Explication XAI**. Synthèse shows the crop, verdict, metadata (YOLO confidence as %, sharpness as raw Laplacian variance, crop visibility) and all 7 question probabilities as score bars with threshold markers read from `GET /api/settings`. Explication XAI lazily loads `GET .../xai` and shows evidence images, criteria, justification and decision trace (see the XAI section below).
  - **Historique (`#/history`)** — paginated table from `GET /api/history` with status filter chips (kept in the hash query), page size selector, refresh button and automatic refresh while active batches are listed.
  - **Paramètres (`#/settings`)** — edit the 3 decision thresholds (accepts `0,75` or `0.75`), client-side validation (0..1, verifier ≤ non-conforming), save only changed fields or reset to defaults; read-only cards for Gemini mode, YOLO, limits and a note that `GEMINI_API_KEY` is configured only in `backend/.env`.
- **Honesty rules in the UI:** whenever the backend reports `is_mock=true`, the dashboard, inspection page, product cards and product modal display a `SIMULATED` / `Simulation` badge; fallback/API-failure products show `A_VERIFIER` with their `decision_source` and `gemini_error_code`; the UI never claims that YOLO detects defects (the product modal labels YOLO confidence as tracking/detection confidence only).
- **No hardcoded production metrics (Phase 7):** `useThresholds()` returns the thresholds exactly as returned by `GET /api/settings`, or `null` while unavailable (no fallback constants). Without them, the dashboard threshold panel shows `—` with "Seuils indisponibles", the product modal states "Seuils de décision indisponibles" and displays raw probabilities only, score bars stay neutral (no ok/warning/danger colouring, no threshold markers) and the upload page hides limits/thresholds. Backend upload error codes (`unsupported_media_type`, `file_too_large`, `empty_file`, `missing_filename`, `upload_failed`) are mapped to French messages while keeping the code and HTTP status visible.
- **Health banner:** the sidebar polls `GET /api/health` every 30 s and shows `API connectée`, `API dégradée` or `API hors ligne`, plus the Gemini mode (`Simulation` / `Live` / `Non configuré`).
- **Unit tests (`npm.cmd test`):** 38 tests via the built-in Node test runner covering French formatting, verdict/defect labels, hash routing, threshold draft parsing/validation/update payloads, inspection list helpers (filtering, counting, polling intervals, pagination, durations) and XAI display helpers (criterion tones/labels, score/threshold formatting, evidence/quality reason labels, crop-quality rows, explanation splitting).
- **Verified live — Phase 6 (headless Chromium via Playwright against real uvicorn in mock mode with temporary storage + Vite dev server; later re-run in Phase 7):** 31/31 frontend unit tests pass; `tsc --noEmit` and `vite build` succeed; dashboard empty state → upload page (invalid `.txt` rejected client-side, `sample_conveyor.mp4` accepted) → upload redirects to `#/inspections/1` → progress `0 % → ... → 100 %` → 4 product cards (2 `NON_CONFORME`, 2 `À vérifier`, all with `SIMULÉ` badges and loaded crop images) → product modal (7 score bars, metadata, reasons, Escape closes and unlocks scroll) → filters/search → history (status filter in hash, empty state for `FAILED`) → settings (client validation errors, save `0,8 / 0.4 / 0.6`, persisted to `STORAGE_DIR/runtime_settings.json`, survives reload, reset restores defaults and deletes the override file) → dashboard updated (1 inspection, 4 bottles, 2 non-conforming, 2 to verify) → unknown route shows "Page introuvable"; mobile 390 px: 0 px horizontal overflow on dashboard, inspection and modal; 0 console errors, 0 page errors, no API key in any API response, page DOM or log. Because Chromium cannot decode `mp4v`, the annotated video area showed the fallback notice with the link to `/api/inspections/1/video` instead of the inline player.
- **Annotated video (browser-compatible H.264 fix):** the final `annotated.mp4` is H.264 (`libx264`, `avc1`) / `yuv420p` / `+faststart`, validated after conversion (codec, pixel format, duration > 0, non-zero size) and served with Range support. Legacy `mp4v` videos can be migrated in place atomically with `python scripts\convert_annotated_videos.py --dry-run` then `python scripts\convert_annotated_videos.py` (existing project batches 1 and 2 were converted: 10.67 s, 960×540, ~721 KB, `moov` before `mdat`).
- **Verified live:** backend 231 tests pass (including H.264/yuv420p/duration/faststart, missing-FFmpeg failure, pipeline failure and endpoint Range 206/416/empty-file tests); frontend `tsc --noEmit`, `vite build` and 31 unit tests pass; Playwright against real uvicorn (mock mode, temp storage, sample upload) + Vite dev server in **Chrome 159** and **Chromium 156**: direct URL `/api/inspections/1/video` and embedded React player both reached `readyState=4`, 960×540, duration 10.67 s, played > 0.8 s and seeked to 5.33 s → ~5.64 s, network showed `206` with `Content-Range` + `video/mp4` + `Accept-Ranges: bytes`, download `batch_0001_annotated.mp4` (721,048 bytes) is H.264/yuv420p, history navigation kept the video playable, 0 console/page errors, no `mp4v` fallback notice, no `.raw.mp4` leftovers. FFmpeg stream report: `Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 960x540, 15 fps`, `Duration: 00:00:10.67` (no separate `ffprobe` binary is installed; FFmpeg reports the same stream metadata and `imageio_ffmpeg.read_frames` agrees: codec `h264`, `yuv420p`, 10.67 s). Existing project batches `batch_0001` and `batch_0002` were migrated and probed as `h264/yuv420p`, 10.67 s, 721,048 bytes.
- **Verified live — Phase 7 (same setup: real uvicorn mock mode with temporary storage + Vite dev server + headless Chromium 156):** pages exercised in the required order — (1) Tableau de bord: real `/api/history`, `/api/health`, `/api/settings` calls, empty-state KPIs from the API, thresholds panel equal to the API values (`≥ 75 % / ≥ 35 % / ≥ 50 %`); (2) Nouvelle inspection: dropzone hint and "Seuils actuels" line match `GET /api/settings`, and intercepting `/api/settings` with `allowed_video_extensions=["mp4"]` + `max_upload_size_mb=5` made the hint, the client-side `.avi` rejection and the >5 Mo rejection follow the API values; real upload of `sample_conveyor.mp4` → 202 → redirect in 0.09 s; (3) Inspection: polling statuses `En cours → Terminé` (progress 0 → 6 → 13 → … → 100 %, 19.3 s), 4 cards matching `/results` (0 conforming, 2 non-conforming, 2 to verify), all SIMULÉ with loaded crops, modal hint/markers from API thresholds (`35 % / 75 %`, clarity `50 %`), 7 score rows, video fallback notice, filters 2/2/4; (4) Historique: row `#1` matches the batch counters from `/api/history`, `FAILED` filter empty state; (5) Paramètres: validation error, save `0,8 / 0.4 / 0.6` → `runtime_settings.json`, dashboard thresholds `≥ 80 % / ≥ 40 % / ≥ 60 %`, modal hint/markers `40 % / 80 % / 60 %`, reset restores `0.75 / 0.35 / 0.5` and deletes the override file; degraded states: `/api/settings` returning 503 → dashboard thresholds all `—` + "Seuils indisponibles", upload shows no default formats/size/thresholds, score bars all neutral without markers, modal says thresholds unavailable; all `/api/*` returning 503 → connection `API hors ligne`, all KPI values `—` with "Données indisponibles", no invented `0`; history `total=150` with 2 loaded batches → KPI hints explicitly say the window ("Calculé sur les 2 dernières inspections (sur 150)", "1 en échec sur les 2 dernières"); backend 415/413 envelopes → French messages with code and HTTP status; 0 console errors and 0 page errors on the main flow, 50 API responses checked, no API key in responses/DOM/logs, no listeners left on ports 8000/5173.

## Explainable AI (XAI)

The XAI module explains every inspected product deterministically from its persisted structured results. It never calls an LLM to write the explanation and never invents evidence or defect localization.

- **Persistence:** `ProductExplanation` (`product_explanations`, 1:1 with `product_inspections`, FK `ON DELETE CASCADE`, created by `Base.metadata.create_all` — no Alembic migration) stores `explanation`, `evidence_images`, `criteria_results`, `decision_reasons`, `decision_thresholds`, `decision_trace`, `quality_information`, `model_information`, `schema_version` and `xai_created_at`. API keys and raw storage paths are never stored or returned.
- **Evidence files:** original / YOLO-annotated frames and the crop copy live under `STORAGE_DIR/evidence/batch_<id>/`; the selected crop remains `STORAGE_DIR/crops/batch_<id>/track_<track_id>.jpg`. Internal metadata may hold storage-relative paths, but the API replaces them with `image_url` API routes.
- **Visual evidence:** the product view exposes the original frame, the same frame annotated with the YOLO bottle bounding box and the selected crop, plus frame/timestamp/fps, frame size, YOLO confidence, sharpness (Laplacian variance), crop visibility and crop-quality metrics/rejection reasons. The YOLO box localizes **the bottle only, never a defect**. No certain defect localization or defect coordinates are produced: the Gemini Decisions API returns only per-question `noul` scores and COCO YOLO only detects `bottle`. An optional on-demand LIME panel (below) adds local superpixel contribution maps for any of the 7 criterion scores, not a defect segmentation.
- **On-demand LIME explanations:** a separate `LimeExplanation` table and `STORAGE_DIR/lime/` artifacts store explanations requested explicitly by the user. The flow segments the real crop with SLIC, masks superpixels, re-sends perturbed images to Gemini with the exact same model/context/questions, fits a local surrogate per criterion and returns signed superpixel contributions, top regions, a warm/cool heatmap, an overlay and perturbation/API/duration metrics. The neighborhood cache is keyed by crop hash + model + prompt + parameters (not criterion), so other criteria reuse the same Gemini calls while producing independent regressions, contributions and artifacts. LIME is refused in mock/unconfigured mode, for simulated products, fallback products and missing scores/crops; no simulated demo is generated. It requires live Gemini, is never triggered automatically, handles HTTP 429/quotas/timeouts without fabricating scores, supports cooperative cancellation and resumes from the partial cache. The UI exposes all 7 criteria (six defects + image clarity) with a selector, per-criterion generation and a comparative view showing each criterion's own heatmap. Canonical keys `label_damage` and `leakage` are preserved; API aliases `label_damage_position` and `visible_leakage` are normalised. Influential regions are local occlusion sensitivity, not certain defect localization, and scores remain uncalibrated API values displayed in points (`P(vrai) × 100`). The plain-language experience (`lime_explanation_service.py`) is computed at read time from persisted values (no migration, no new Gemini call, compatible with older explanations) and adds a deterministic French summary, enriched top regions with approximate positions, R² fidelity level, warnings for low perturbations/superpixels, explicit limitations and the project thresholds used (`R² < 0.50` low, `0.50–0.75` moderate, `≥ 0.75` good; perturbations minimum 20, recommended 40; superpixels minimum 4, recommended 8–12, warning below 8). These thresholds are project heuristics, not universal standards, and R² is neither a confidence probability nor a correctness guarantee.
- **Feature-based explanations:** all 7 criteria (6 defects + image clarity) are returned individually with `result` / `result_label` (`defaut_confirme`, `defaut_a_verifier`, `signal_non_confirme`, `sous_le_seuil`, `conforme`, `qualite_insuffisante`, `qualite_acceptable`, `non_evalue`), `P(vrai)` and API confidence only when genuinely available, threshold comparison, and an uncertainty note. These values are uncalibrated API outputs, not calibrated probabilities; missing scores stay null and display as `—` / `non_evalue`.
- **Textual explanation:** `explanation_generator.py` builds deterministic French paragraphs from the verdict, criteria results, thresholds and decision reasons. The text is explicitly presented as a restitution of structured results, not a causal proof and not Gemini's internal reasoning. The trace is ordered as `image → criteria → scores → decision_rules → final_verdict → justification`.
- **Thresholds and trace:** `decision_thresholds` records the threshold snapshot used at decision time (`source="snapshot_at_decision_time"`, `calibrated=false`). The trace response also carries the structured decision reasons and the ordered steps.
- **Legacy products:** a product without a `ProductExplanation` row is reconstructed read-only (`persisted=false`, `legacy=true`, `warnings`). No DB row or file is written: original/annotated evidence is marked unavailable with `legacy_xai_not_recorded` (an existing valid crop is still served), and thresholds are reconstructed from stored reasons and/or current settings with an explicit legacy source.
- **Evidence security:** evidence file resolution only accepts the exact expected path for `(batch_id, track_id, kind)` under `evidence/batch_<id>/` or `crops/batch_<id>/`. An invalid stored path yields `available=false` with reason `invalid_evidence_path`; missing/empty files yield `file_missing` / `file_empty`. The image endpoint serves JPEG inline with `X-Content-Type-Options: nosniff` and `Cache-Control: no-store`, and returns `404 evidence_image_not_available` otherwise. Stored paths, API keys and absolute storage paths are never exposed.
- **Frontend:** the product modal has **Synthèse** and **Explication XAI** tabs; the XAI tab loads lazily with cancel-on-unmount, loading/error/retry states and resets to Synthèse when the product changes or the modal closes. It renders evidence cards (with explicit French unavailable reasons and no invented image), the 7-criterion table, justification paragraphs, threshold snapshot, reasons, ordered trace, guardrail notes, model/role info and image/crop quality. Legacy, mock (`SIMULATED`) and fallback (`A_VERIFIER`) products show dedicated notices. Pure display helpers live in `frontend/src/lib/xai.ts` and are tested with the Node test runner; no npm package was added.
- **Verification:** backend XAI tests cover explanation generation, criteria/quality payloads, trace, strict evidence path resolution/security, legacy reconstruction and all XAI endpoints; LIME tests cover segmentation/masks/fitting/rendering, live-only Gemini evaluator (fake client), caching/cross-criterion reuse, all 7 criteria independence, aliases, criterion without score, cooperative cancellation, HTTP 429/quotas, job conflict/resume, artifact path security, all LIME endpoints, offline stability metrics and the deterministic plain-language narrative (7 criteria, thresholds, warnings, weak-only/empty/missing-coordinate cases, data preservation and no Gemini call at read time). The full backend suite passes. Frontend: `npm.cmd test` (46 tests), `tsc --noEmit` and `vite build` pass. The XAI and LIME panels were not yet replayed in an automated browser session during this step.

## API reference

All endpoints are under `/api`; interactive docs are at `/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | API, database, YOLO and Gemini mode health |
| POST | `/api/inspections` | Upload a video (`multipart/form-data`, field `file`) and queue inspection (202) |
| GET | `/api/inspections/{batch_id}` | Batch status, counters, progress and resource URLs |
| GET | `/api/inspections/{batch_id}/progress` | Polling payload (stage, frames, percent, counts) |
| GET | `/api/inspections/{batch_id}/results` | Batch summary + products with verdicts, scores and crop URLs |
| GET | `/api/inspections/{batch_id}/video` | Annotated MP4 inline (COMPLETED batches only) |
| GET | `/api/inspections/{batch_id}/products/{track_id}/crop` | Best-crop JPEG for one product |
| GET | `/api/inspections/{batch_id}/products/{track_id}/xai` | Full XAI view (criteria, evidence metadata, rules, trace, model/quality info) |
| GET | `/api/inspections/{batch_id}/products/{track_id}/xai/criteria` | Per-criterion XAI results and score interpretation |
| GET | `/api/inspections/{batch_id}/products/{track_id}/xai/evidence` | Evidence image metadata and API URLs |
| GET | `/api/inspections/{batch_id}/products/{track_id}/xai/evidence/{kind}` | Evidence JPEG (`original`, `annotated` or `crop`) |
| GET | `/api/inspections/{batch_id}/products/{track_id}/xai/trace` | Decision thresholds, reasons and ordered trace |
| GET | `/api/inspections/{batch_id}/products/{track_id}/lime` | LIME availability, defaults, cached explanations and active job |
| POST | `/api/inspections/{batch_id}/products/{track_id}/lime/jobs` | Start or reuse an on-demand LIME job (202 new job / 200 cached result) |
| GET | `/api/inspections/{batch_id}/products/{track_id}/lime/jobs/{job_id}` | LIME job status/progress/error |
| POST | `/api/inspections/{batch_id}/products/{track_id}/lime/jobs/{job_id}/cancel` | Request cooperative LIME cancellation |
| GET | `/api/inspections/{batch_id}/products/{track_id}/lime/explanations/{criterion}` | Latest persisted LIME explanation for one criterion |
| GET | `/api/inspections/{batch_id}/products/{track_id}/lime/explanations/{criterion}/images/{kind}` | LIME PNG (`original`, `segmentation`, `heatmap` or `overlay`) |
| GET | `/api/inspections/{batch_id}/report/csv` | CSV report download (COMPLETED batches only) |
| GET | `/api/inspections/{batch_id}/report/json` | JSON report download (COMPLETED batches only) |
| GET | `/api/history` | Paginated batch list (`page`, `limit` 1-100, optional `status`) |
| GET | `/api/settings` | Effective non-secret settings and Gemini mode |
| POST | `/api/settings` | Update or reset runtime decision thresholds |
| POST | `/api/chat` | Chatbot RAG, avec contexte facultatif de lot et de produit |

Errors use a consistent envelope: `{"error": {"code": "...", "message": "..."}}`. API error codes: `batch_not_found` (404), `product_not_found` (404), `crop_not_available` (404), `video_not_available` (404), `evidence_image_not_available` (404), `batch_not_completed` (409), `unsupported_media_type` (415), `file_too_large` (413), `empty_file` (400), `missing_filename` (400), `invalid_settings` (422), `processing_unavailable` (503), `upload_failed` (500), `validation_error` (422), plus the generic HTTP codes.

## Known limitations

- Detection is limited to the pretrained COCO `bottle` class; it does not detect caps, labels or defects as objects.
- Track ids come from ByteTrack and can occasionally fragment/skip on missed detections; each finalized id is still inspected at most once.
- Missing crops and Gemini API failures degrade the affected product to `A_VERIFIER`; they are not retried automatically (an operator can reprocess the batch with `allow_reprocess=True`).
- A batch that fails partway may keep products already persisted before the failure; its status is `FAILED` and its counters reflect only those persisted products.
- Best-crop weights and thresholds are initial engineering values, not calibrated on a production dataset.
- Decision thresholds are initial engineering values, not calibrated probabilities.
- XAI scores (`P(vrai)` and API confidence) are uncalibrated API values, not calibrated probabilities, and no statistical confidence interval is provided. The deterministic explanation is a restitution of structured results, not a causal proof and not Gemini's internal reasoning.
- No certain defect localization, Grad-CAM or defect coordinates are available: Gemini Decisions returns only per-question `noul` scores and COCO YOLO only localizes `bottle`. The UI explicitly presents the YOLO box as bottle localization only and never fabricates defect localization. The on-demand LIME panel provides local superpixel occlusion sensitivity for any of the 7 criterion scores; it is not a certain defect localization, not a causal proof and not a calibrated probability.
- LIME calls Gemini live several times per explanation (one call per unique perturbed image, all 7 questions each), so it costs tokens/time and can hit HTTP 429 quotas; partial successful calls are cached for resume and no partial result is shown as complete. The plain-language narrative itself makes no Gemini call and does not modify LIME weights or scores. Stability across seeds is evaluated explicitly with `scripts/run_lime_experiments.py` (real Gemini calls, isolated temporary storage); Gemini nondeterminism, masking out-of-distribution effects, local-surrogate R² limits and the indicative project thresholds (not universal standards) are documented in `docs/lime.md`. Grad-CAM on the YOLO bottle detector is postponed to phase 2 and is separate from Gemini score explanation.
- Products created before XAI persistence have no stored `ProductExplanation`: their XAI view is reconstructed read-only with `legacy=true`. Original/annotated evidence remains unavailable (`legacy_xai_not_recorded`), thresholds are reconstructed with an explicit legacy source, and only an existing valid crop can be served; there is no backfill of missing evidence.
- Processing runs sequentially on CPU in the MVP (about 0.1 s per 960x540 frame for YOLOv8n on the development machine); throughput is limited by video length and Gemini request delay.
- The job queue is in-memory with one worker: batches left `PENDING`/`PROCESSING` by a server restart are marked `FAILED` (`interrupted: ...`) and must be uploaded again (there is no reprocess endpoint yet).
- `GET /api/inspections/{batch_id}/results` works for any existing batch (partial data while processing); video and reports require `COMPLETED`.
- Runtime threshold overrides live in `STORAGE_DIR/runtime_settings.json`; deleting the file or posting `{"reset": true}` restores the `.env`/default values. Changing thresholds does not re-evaluate stored batches.
- Annotated videos are H.264 / `yuv420p` MP4 (`+faststart`) produced through FFmpeg (`imageio-ffmpeg` is listed in `backend/requirements.txt`; `FFMPEG_BINARY` can point to a custom executable). FFmpeg/libx264 must be present — the bundled `imageio-ffmpeg` binary covers this — otherwise the batch fails with `ffmpeg_unavailable` rather than publishing an unplayable `mp4v` video. Pre-existing `mp4v` files from older runs are converted with `python scripts\convert_annotated_videos.py`.
- The dashboard has no authentication (local MVP) and the frontend has no component/E2E test suite in the repository: only the pure helper modules are unit-tested with `npm.cmd test`; the UI was verified manually/automated against a live mock-mode backend during Phases 6–7.
- If `GET /api/settings` is unavailable, the UI deliberately shows no thresholds and no upload limits (score bars stay neutral, dashboard thresholds show `—`) until the backend recovers; uploads are still accepted and validated by the backend (extension/size errors are returned by the API).
- Dashboard KPIs are computed in the browser from the newest 100 batches returned by `GET /api/history`, not by a dedicated aggregation endpoint.
- The annotated video player, product modal and upload rely on browser APIs (`<video>`, XHR upload progress, `File`/drag-and-drop); very old browsers are not supported.


## RAG et chatbot conversationnel

CosmeticVision AI intègre un chatbot capable de répondre aux questions
sur le contrôle qualité, les défauts, les procédures et les inspections.

### Technologies utilisées

- Groq API : génération des réponses conversationnelles.
- ChromaDB : stockage et recherche des passages documentaires.
- Sentence Transformers : génération des embeddings.
- MiniLM multilingue : modèle `paraphrase-multilingual-MiniLM-L12-v2`.
- FastAPI : endpoint `POST /api/chat`.
- React et TypeScript : widget conversationnel.
- SQLite et SQLAlchemy : récupération des résultats d’inspection.

### Fonctionnement

Question utilisateur
→ Recherche dans ChromaDB
→ Récupération des passages pertinents
→ Génération de la réponse avec Groq
→ Affichage dans le chatbot

Pour une question sur un flacon, le chatbot récupère les résultats
enregistrés dans SQLite à partir du lot et de la piste sélectionnés.

### Documentation utilisée

Les documents Markdown se trouvent dans `backend/knowledge/`.

- `01_procedure_controle.md`
- `02_defauts_recherches.md`
- `03_guide_utilisation.md`
- `04_seuils_regles_decision.md`
- `05_faq.md`

### Configuration

Ajouter dans `backend/.env`

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Utiliser une clé Groq valide et un modèle accessible sur votre compte.
La clé doit rester dans le backend.

### Création de l’index RAG

Depuis le dossier `backend/`

```powershell
python scripts/index_knowledge.py
```

Cette commande télécharge le modèle d’embeddings si nécessaire et
enregistre l’index dans `storage/knowledge_index/`.

Après modification des documents Markdown, relancer cette commande.

### Installation des dépendances

Depuis la racine du projet, ouvrir PowerShell.

**1. Installer les dépendances du backend**

```powershell
cd backend
### (si vous voulez installer dans une environnement virtuelle)
### python -m venv venv
###.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Cette commande installe les bibliothèques nécessaires au backend,
au RAG et au chatbot, notamment FastAPI, ChromaDB,
Sentence Transformers et Groq.

**2. Installer les dépendances du frontend**

Dans un deuxième terminal, depuis la racine du projet

```powershell
cd frontend
npm ci
```

**3. Configurer les clés API**

Créer le fichier `backend/.env` à partir de `backend/.env.example`
et renseigner sa propre clé Groq.
**met ca dans le fichier :**
GROQ_API_KEY=ton propre cle groq
GROQ_MODEL=openai/gpt-oss-120b
RAG_MAX_DISTANCE=1.0
### Démarrage et test du chatbot dans l’interface

**1. Démarrer le backend**

Depuis la racine du projet, ouvrir PowerShell.

```powershell
cd backend
.\venv\Scripts\Activate.ps1
python scripts/index_knowledge.py
python -m uvicorn app.main:app --reload --port 8000
```

La création de l’index est nécessaire au premier démarrage
et après modification des documents de connaissances.

**2. Démarrer le frontend**

Ouvrir un deuxième terminal depuis la racine du projet.

```powershell
cd frontend
npm ci
npm run dev
```

**3. Tester le chatbot**

Ouvrir http://localhost:5173

- Cliquer sur l’icône du chatbot en bas à droite.
- Poser une question sur CosmeticVision AI.
- Vérifier que la réponse s’affiche correctement.
- Ouvrir le détail d’un flacon et cliquer sur « Questionner ce flacon »
  pour poser une question sur ses résultats.
- Utiliser l’icône de réduction pour minimiser le chatbot.


## Déploiement sur Google Cloud

L'application est déployée sur **Cloud Run** dans un conteneur Docker unique
(dashboard React + API FastAPI + YOLOv8n + index RAG). Les données sont
stockées hors du conteneur pour survivre aux redémarrages et aux mises à jour.

### Architecture

```
Utilisateur (compte Google autorisé)
        │ HTTPS
        ▼
   IAP : authentification Google + liste d'accès
        │
        ▼
 Cloud Run « cosmeticvision » (2 vCPU, 4 Gio, 1 instance)
   React + FastAPI + YOLOv8n + ByteTrack + ChromaDB (index RAG)
     │              │                │              │
     ▼              ▼                ▼              ▼
 Cloud SQL      Cloud Storage     Gemini         Groq
 PostgreSQL 16  /mnt/storage      Decision API   chatbot
 historique     vidéos, crops,    (verdicts)     (réponses)
                LIME, réglages
        ▲
 Secret Manager : GEMINI_API_KEY, GROQ_API_KEY, DATABASE_URL
```

### Ressources Google Cloud

| Ressource | Nom | Rôle |
|---|---|---|
| Projet | `cosmeticvision` | Regroupe toutes les ressources et la facturation |
| Région | `europe-west1` | Région unique pour toutes les ressources |
| Cloud Run | `cosmeticvision` | Exécute l'application |
| Artifact Registry | `cosmeticvision` | Stocke l'image Docker (`app:vN`) |
| Cloud SQL | `cosmeticvision-db` (PostgreSQL 16, `db-g1-small`) | Historique des inspections, sauvegarde quotidienne à 02:00 |
| Cloud Storage | `cosmeticvision-storage-<PROJECT_NUMBER>` | Vidéos, vidéos annotées, crops, images LIME, `runtime_settings.json` |
| Secret Manager | `gemini-api-key`, `groq-api-key`, `database-url` | Secrets lus par Cloud Run au démarrage |
| Compte de service | `cosmeticvision-sa` | Identité de l'application (moindre privilège) |
| IAP | sur le service Cloud Run | Accès réservé aux comptes Google autorisés |

### Où sont stockées les données

| Donnée | Emplacement |
|---|---|
| Lots, produits, verdicts, scores, données XAI/LIME | Cloud SQL (`inspection_batches`, `product_inspections`, …) |
| Vidéos envoyées | `gs://<BUCKET>/uploads/` |
| Vidéos annotées (H.264) | `gs://<BUCKET>/outputs/batch_<id>/` |
| Meilleurs crops | `gs://<BUCKET>/crops/batch_<id>/` |
| Explications LIME | `gs://<BUCKET>/lime/` |
| Seuils modifiés à l'exécution | `gs://<BUCKET>/runtime_settings.json` |
| Index RAG (ChromaDB, 46 passages) | Dans l'image : `/srv/storage/knowledge_index`, reconstruit à chaque build |

Le bucket est monté dans le conteneur sur `/mnt/storage` (Cloud Storage FUSE)
et désigné par `STORAGE_DIR`. La base est désignée par `DATABASE_URL`
(SQLAlchemy + pilote `psycopg`) : aucun changement de code n'est nécessaire
entre SQLite (local) et PostgreSQL (cloud).

### Fichiers de déploiement

| Fichier | Rôle |
|---|---|
| `Dockerfile` | Build en 2 étapes : compilation React (Node 22), puis Python 3.12 avec PyTorch CPU, dépendances, `yolov8n.pt` et construction de l'index RAG |
| `.dockerignore` | Exclut `.env`, `node_modules`, `storage/`, tests et poids locaux |
| `backend/app/cloud.py` | Point d'entrée de production : sert l'API et le dashboard compilé sur la même URL |

En local, rien ne change : `uvicorn app.main:app` et `npm run dev` fonctionnent comme avant.

### Prérequis

- Un compte Google Cloud avec facturation (l'essai gratuit suffit).
- Une clé **Gemini** (Google AI Studio) et une clé **Groq** (console.groq.com).
- Les commandes s'exécutent dans **Cloud Shell** (`gcloud`, `git` et Docker sont préinstallés).

> **Saisie des secrets :** les commandes `read -rsp` doivent être collées
> **seules**. On appuie sur Entrée, puis on colle la valeur quand le terminal
> l'attend. Ne jamais coller un secret directement dans une commande.

### 1. Variables et projet

```bash
cat >> ~/.bashrc <<'EOF'
export PROJECT_ID=cosmeticvision
export REGION=europe-west1
EOF
source ~/.bashrc
gcloud config set project $PROJECT_ID
gcloud config set run/region $REGION

PROJECT_NUMBER=$(gcloud projects describe $PROJECT_ID --format='value(projectNumber)')
cat >> ~/.bashrc <<EOF
export PROJECT_NUMBER=$PROJECT_NUMBER
export SA=cosmeticvision-sa@$PROJECT_ID.iam.gserviceaccount.com
export BUCKET=cosmeticvision-storage-$PROJECT_NUMBER
export IMAGE_BASE=$REGION-docker.pkg.dev/$PROJECT_ID/cosmeticvision/app
EOF
source ~/.bashrc
```

### 2. Services

```bash
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com secretmanager.googleapis.com \
  sqladmin.googleapis.com storage.googleapis.com iap.googleapis.com
```

### 3. Comptes de service et droits

```bash
gcloud iam service-accounts create cosmeticvision-sa --display-name="CosmeticVision AI (application)"

# L'application peut se connecter à Cloud SQL
gcloud projects add-iam-policy-binding $PROJECT_ID --condition=None \
  --member="serviceAccount:$SA" --role="roles/cloudsql.client"

# Cloud Build peut construire et publier l'image
gcloud projects add-iam-policy-binding $PROJECT_ID --condition=None \
  --member="serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
  --role="roles/run.builder"
```

### 4. Secrets Gemini et Groq

```bash
gcloud secrets create gemini-api-key --replication-policy=automatic
gcloud secrets create groq-api-key --replication-policy=automatic
```

Pour chaque clé, une ligne à la fois :

```bash
read -rsp "Clé : " KEY; echo
echo ${#KEY}                       # doit être > 0
printf '%s' "$KEY" | gcloud secrets versions add gemini-api-key --data-file=-   # ou groq-api-key
unset KEY
```

```bash
for s in gemini-api-key groq-api-key; do
  gcloud secrets add-iam-policy-binding $s \
    --member="serviceAccount:$SA" --role="roles/secretmanager.secretAccessor"
done
```

### 5. Base Cloud SQL

```bash
gcloud sql instances create cosmeticvision-db \
  --database-version=POSTGRES_16 --edition=enterprise --tier=db-g1-small \
  --region=$REGION --storage-type=SSD --storage-size=10 \
  --availability-type=zonal --backup-start-time=02:00

gcloud sql databases create cosmeticvision --instance=cosmeticvision-db
```

Le mot de passe et le secret doivent être créés **dans la même session** :

```bash
DB_PASS=$(openssl rand -hex 16)
gcloud sql users create cosmeticvision --instance=cosmeticvision-db --password="$DB_PASS"

SQL_CONN=$(gcloud sql instances describe cosmeticvision-db --format='value(connectionName)')
echo "export SQL_CONN=$SQL_CONN" >> ~/.bashrc

printf '%s' "postgresql+psycopg://cosmeticvision:${DB_PASS}@/cosmeticvision?host=/cloudsql/${SQL_CONN}" \
  | gcloud secrets create database-url --replication-policy=automatic --data-file=-
unset DB_PASS

gcloud secrets add-iam-policy-binding database-url \
  --member="serviceAccount:$SA" --role="roles/secretmanager.secretAccessor"
```

### 6. Bucket Cloud Storage

```bash
gcloud storage buckets create gs://$BUCKET --location=$REGION \
  --uniform-bucket-level-access --public-access-prevention

gcloud storage buckets add-iam-policy-binding gs://$BUCKET \
  --member="serviceAccount:$SA" --role="roles/storage.objectUser"
```

### 7. Construction de l'image

```bash
gcloud artifacts repositories create cosmeticvision \
  --repository-format=docker --location=$REGION

cd ~/COSMETICVISION-AI
gcloud builds submit --tag $IMAGE_BASE:v1 --timeout=3600 --machine-type=e2-highcpu-8
```

Le build construit aussi l'index RAG. Pour le vérifier :
`gcloud builds log <BUILD_ID> | grep "Index prêt"`.

### 8. Déploiement sur Cloud Run

```bash
gcloud run deploy cosmeticvision \
  --image $IMAGE_BASE:v1 --region $REGION \
  --service-account $SA \
  --execution-environment gen2 \
  --cpu 2 --memory 4Gi \
  --min-instances 1 --max-instances 1 --concurrency 40 \
  --no-cpu-throttling --timeout 600 \
  --add-cloudsql-instances $SQL_CONN \
  --add-volume name=storage,type=cloud-storage,bucket=$BUCKET \
  --add-volume-mount volume=storage,mount-path=/mnt/storage \
  --set-env-vars STORAGE_DIR=/mnt/storage,GEMINI_MOCK_MODE=false,GEMINI_MODEL=gemini-decision-1,GROQ_MODEL=openai/gpt-oss-120b,MAX_UPLOAD_SIZE_MB=30 \
  --set-secrets GEMINI_API_KEY=gemini-api-key:latest,GROQ_API_KEY=groq-api-key:latest,DATABASE_URL=database-url:latest \
  --no-allow-unauthenticated
```

| Option | Raison |
|---|---|
| `--min-instances 1 --max-instances 1` | Toujours disponible ; une seule instance, car la file d'attente des vidéos est en mémoire |
| `--no-cpu-throttling` | L'analyse continue après la réponse HTTP 202 |
| `--execution-environment gen2` | Requis pour monter le bucket comme dossier |
| `--timeout 600` | Les explications LIME peuvent être longues |
| `MAX_UPLOAD_SIZE_MB=30` | Cloud Run limite les requêtes HTTP/1 à 32 Mio |

Vérification :

```bash
URL=$(gcloud run services describe cosmeticvision --region $REGION --format='value(status.url)')
echo "export URL=$URL" >> ~/.bashrc
curl -s -H "Authorization: Bearer $(gcloud auth print-identity-token)" $URL/api/health
```

Attendu : `"status": "ok"`, base `postgresql+psycopg`, YOLO disponible, Gemini en mode `live`.

### 9. Accès réservé avec IAP

Projet sans organisation, la configuration se fait en deux temps.

**Console**
1. Cloud Run → `cosmeticvision` → **Sécurité** → *Require authentication* → **Identity-Aware Proxy (IAP)** → redéployer.
2. Google Auth Platform → **Branding** : audience **External**.
3. Google Auth Platform → **Audience** → **Utilisateurs test** : ajouter chaque adresse autorisée.
4. Google Auth Platform → **Clients** → **Web application**, avec l'URI de redirection :
   `https://iap.googleapis.com/v1/oauth/clientIds/<CLIENT_ID>:handleRedirect`

**Cloud Shell : déclarer le client OAuth**

```bash
nano /tmp/iap_settings.yaml
```
```yaml
access_settings:
  oauth_settings:
    client_id: "<CLIENT_ID>.apps.googleusercontent.com"
    client_secret: "<CLIENT_SECRET>"
```
```bash
gcloud iap settings set /tmp/iap_settings.yaml --project=$PROJECT_ID
rm -f /tmp/iap_settings.yaml
```

**Autoriser un utilisateur** (en plus de l'ajouter aux utilisateurs test) :

```bash
gcloud iap web add-iam-policy-binding \
  --member=user:ADRESSE@gmail.com --role=roles/iap.httpsResourceAccessor \
  --region=$REGION --resource-type=cloud-run --service=cosmeticvision
```

Lister ou retirer les accès : `gcloud iap web get-iam-policy …` ou
`gcloud iap web remove-iam-policy-binding …`, avec les mêmes options.

### Mettre à jour l'application

```bash
cd ~/COSMETICVISION-AI && git pull
gcloud builds submit --tag $IMAGE_BASE:v2 --timeout=3600 --machine-type=e2-highcpu-8
gcloud run deploy cosmeticvision --image $IMAGE_BASE:v2 --region $REGION
```

Incrémenter le tag (`v2`, `v3`…) à chaque mise à jour. La configuration
(base, bucket, secrets, IAP) est conservée. Éviter de déployer pendant une
analyse : le lot en cours serait marqué `FAILED` au redémarrage.

Pour ajouter un document au RAG : ajouter un fichier `.md` dans
`backend/knowledge/`, puis reconstruire l'image.

### Sécurité

- **IAP** : seuls les comptes Google autorisés atteignent l'application (sinon 403).
- **Moindre privilège** : `cosmeticvision-sa` peut seulement se connecter à Cloud SQL, lire ses 3 secrets et écrire dans son bucket.
- **Aucun secret dans le code ni sur GitHub** : tout passe par Secret Manager.
- **Bucket privé** : `public-access-prevention` activé.
- **Base non exposée** : connexion par le connecteur Cloud SQL (`/cloudsql/…`).

### Dépannage

| Symptôme | Cause / solution |
|---|---|
| `Empty Google Account OAuth client ID(s)/secret(s)` | Client OAuth IAP non configuré (étape 9) |
| « Accès bloqué » | Adresse absente des **Utilisateurs test** |
| « You don't have access » | Rôle `iap.httpsResourceAccessor` manquant pour ce compte |
| `redirect_uri_mismatch` | URI de redirection du client OAuth incorrecte |
| Erreur de connexion à la base | Le secret `database-url` ne correspond pas au mot de passe actuel : ajouter une nouvelle version |
| Le chatbot ignore les documents | Index RAG absent : vérifier `Index prêt` dans les logs du build |
| `Clé Groq non configurée` | Secret `groq-api-key` vide ou non lisible par `cosmeticvision-sa` |

Logs : `gcloud run services logs read cosmeticvision --region $REGION --limit 50`

### Coûts estimés (2 semaines)

| Service | Coût approximatif |
|---|---|
| Cloud Run (2 vCPU, 4 Gio, toujours actif) | ~4 $ / jour |
| Cloud SQL `db-g1-small` | ~12 $ |
| Cloud Build, Artifact Registry, Cloud Storage | quelques centimes à 1 $ |
| Gemini Decision, Groq | offres gratuites |
| **Total** | **~70 $**, couvert par le crédit d'essai |

Une alerte de budget à 80 $ est configurée.

### Suppression

Télécharger les rapports CSV utiles, puis supprimer le projet entier :
**IAM et administration → Paramètres → Arrêter**. Toutes les ressources
(Cloud Run, Cloud SQL, bucket, secrets, images) sont supprimées.