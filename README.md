# CosmeticVision AI

Professional AI-powered industrial visual quality inspection platform for cosmetic
plastic bottles moving on a conveyor belt.

- **Computer vision:** pretrained Ultralytics YOLOv8n (COCO class `bottle`, id 39) + ByteTrack tracking. YOLO locates bottles only; it never claims to detect defects.
- **AI decisions:** Google Gemini Decisions API (`gemini-decision-1`, `v1beta`) through the official `google-genai` SDK. One batched request per finalized bottle, using only its best selected crop.
- **Verdicts:** `CONFORME`, `NON_CONFORME`, `A_VERIFIER`.
- **Mock mode:** `GEMINI_MOCK_MODE=true` produces clearly labelled `SIMULATED` results without calling Gemini.

> Project status: **Phases 1–7 complete** (backend foundation + Gemini Decisions service + computer vision pipeline + inspection pipeline integration + FastAPI endpoints + React dashboard + frontend pages connected to real endpoints with no hardcoded production metrics). Later phases add end-to-end tests and final documentation.

## Architecture (target)

```
Video Upload -> OpenCV reader -> YOLOv8n + ByteTrack -> best crop selection
     -> Gemini Decisions API (1 request / bottle) -> decision engine
     -> SQLite -> annotated video -> FastAPI -> React dashboard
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
│   │   ├── schemas.py         # Pydantic API schemas (health, inspections, reports, 
│   |   ├── routers/chat.py
│   |   └── services/knowledge_search.pysettings)
│   │   ├── errors.py          # APIError -> shared {"error": {...}} envelope
│   │   ├── dependencies.py    # shared FastAPI dependencies (settings, job manager)
│   │   ├── api_helpers.py     # ORM -> safe API payloads, progress, storage path guard
│   │   ├── logging_config.py
│   │   ├── routers/
│   │   │   ├── health.py       # GET /api/health
│   │   │   ├── inspections.py  # upload, status, progress, results, video, crop, reports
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
│   │       ├── inspection_pipeline.py  # CV -> Gemini -> decision engine -> SQLite (Phase 4)
│   │       ├── job_manager.py      # background worker queue, cached pipeline, startup recovery
│   │       ├── reporting.py        # CSV / JSON report builders
│   │       └── settings_store.py   # runtime threshold overrides (storage JSON, no secrets)
│   ├── scripts/generate_sample_video.py  # builds samples/sample_conveyor.mp4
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
│   │   ├── lib/               # format, labels (French), router, thresholds, inspections helpers
│   │   ├── state/AppContext.tsx  # settings + health shared state (health refresh every 30 s)
│   │   ├── hooks/useHashRoute.ts
│   │   ├── components/        # Layout, Badges, ProgressBar, States, StatCard, ScoreBars,
│   │   │                      # ProductCard, ProductDetail (modal), UploadDropzone
│   │   └── pages/             # DashboardPage, UploadPage, InspectionPage, HistoryPage, SettingsPage
│   └── tests/                 # node --test unit tests (format, labels, router, thresholds, inspections)
├── storage/ 
|       |── knowledge_index/                  # runtime data: uploads/, outputs/, crops/, SQLite DB (gitignored)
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

Tests use a temporary storage folder, force `GEMINI_MOCK_MODE=true` and an empty API key, and never call Gemini or modify real data. Most CV tests use a fake tracker; `tests/test_sample_video_integration.py` additionally runs the real YOLOv8n + ByteTrack pipeline on `backend/samples/sample_conveyor.mp4` (skipped automatically if `backend/yolov8n.pt` is missing; takes roughly 15-20 s on CPU). `tests/test_inspection_pipeline.py` covers batch/product persistence and every fallback with a fake analyzer and fake decision service; `tests/test_pipeline_integration.py` runs the complete Phase 4 pipeline on the same sample video in mock mode (also skipped if the weights or sample video are missing). Phase 5 API tests (`tests/test_api_inspections.py`, `tests/test_api_settings.py`, `tests/test_job_manager.py`) use fake analyzers/decision services and an inline or real background job manager, so they stay fast and never load YOLO.

## Configuration (backend/.env)

| Variable | Default | Purpose |
|---|---|---|
| `STORAGE_DIR` | `<project>/storage` | Uploads, outputs, crops and SQLite database |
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
- **Outputs:** `VideoAnalyzer.analyze_video(video_path, annotated_output_path=..., crop_output_dir=..., progress_callback=...)` returns `VideoAnalysisResult` (fps, size, processed frames, detections total, unique tracks, finalization counts, `FinalizedTrack` list with selected-crop metadata/frame number/timestamp/quality/crop path). Best crops are saved as JPEG `track_<id>.jpg`; the annotated video is MP4 (`mp4v`) with zone band, track boxes (`#id`, confidence, `Q:` quality, `DONE` when finalized) and a HUD.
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
- **Outputs:** best crops are saved under `STORAGE_DIR/crops/batch_<id>/track_<track_id>.jpg`; the annotated video is written under `STORAGE_DIR/outputs/batch_<id>/annotated.mp4`. Paths are stored relative to `STORAGE_DIR` when they are inside storage.
- **Progress:** the analyzer's per-frame callback updates `total_frames` / `processed_frames` every 10 frames and on the final frame; an optional external `progress_callback(processed, total)` is forwarded.
- **Sequential execution:** a module-level lock serialises `process_batch` calls (even across pipeline instances), protecting the shared YOLO/ByteTrack state and the Gemini rate limiter in the CPU MVP.
- **Reprocessing:** calling `process_batch` on an already completed (or partially processed) batch raises `batch_already_processed` unless `allow_reprocess=True`, which first clears that batch's stored products and output files.
- **Verified on the sample video (mock mode, no API call):** 4 finalized tracks -> 4 persisted products (2 `NON_CONFORME`, 2 `A_VERIFIER`), 4 crop files, 160-frame annotated MP4, all decisions labelled `SIMULATED`. A single live Gemini call through the same pipeline on a saved crop returned `CONFORME` with 1 attempt and stored the live metadata and scores.

## API endpoints and background processing (Phase 5)

- **Upload:** `POST /api/inspections` accepts `multipart/form-data` with field `file`. The extension must be in `ALLOWED_VIDEO_EXTENSIONS` (415 otherwise) and the size is limited to `MAX_UPLOAD_SIZE_MB` (413). The file is streamed to `STORAGE_DIR/uploads/upload_<uuid>.<ext>`; the original filename is sanitised and stored for display only. A `PENDING` batch is created and queued, and the endpoint returns **HTTP 202** immediately with the batch summary.
- **Background worker:** `InspectionJobManager` runs one worker thread and processes batches sequentially through `InspectionPipeline.process_batch` (the cached pipeline is rebuilt when thresholds change, so YOLO weights stay loaded between batches). Pipeline failures are logged and reflected in the batch row (`FAILED` + sanitised `error_message`). The queue is in memory: at startup, batches left `PENDING`/`PROCESSING` by a previous process are marked `FAILED` with `interrupted: ...`.
- **Progress polling:** `GET /api/inspections/{batch_id}/progress` returns `stage` (`queued`, `analyzing`, `deciding`, `completed`, `failed`), `processed_frames`/`total_frames`, `progress_percent` (capped at 99% while Gemini decisions are still running, 100% when `COMPLETED`), product counts, `is_mock` and `error_message`.
- **Results:** `GET /api/inspections/{batch_id}/results` returns the batch summary plus products ordered by insertion (track order). Each product exposes `verdict`, `severity`, all 7 `defect_scores` (`probability`/`confidence`), `detected_defects`, `decision_reasons`, `decision_source` (`gemini` or `fallback`), `gemini_error_code`, `is_mock` and a `crop_url` (null when no acceptable crop). Results are available for any existing batch (possibly partial while processing); raw Gemini payloads and storage paths are never returned.
- **Outputs:** the annotated video is served inline from `/api/inspections/{batch_id}/video`; each crop from `/api/inspections/{batch_id}/products/{track_id}/crop`. Both require the batch to exist; the video also requires `COMPLETED` and an existing file. Stored paths are resolved inside `STORAGE_DIR` only (path-traversal guard).
- **Reports (COMPLETED batches only, 409 otherwise):** CSV (`text/csv`, UTF-8 BOM, `Content-Disposition: attachment`, 31 columns: batch/product metadata, verdict, reasons, metrics and 7 x probability/confidence; text cells are protected against spreadsheet formula injection) and JSON (`generated_at`, `batch`, `products`). Verdicts stay in their French codes.
- **History:** `GET /api/history?page=1&limit=20&status=...` returns newest-first batches, `total`, `page`, `limit`.
- **Settings:** `GET /api/settings` returns the effective non-secret configuration and Gemini mode (`mock` / `live` / `unconfigured`, plus `api_key_configured` only). `POST /api/settings` updates only `defect_non_conforme_threshold`, `defect_verifier_threshold` and `clarity_insufficient_threshold` (each 0..1, verifier <= non-conforming, merged with existing values) or `{"reset": true}`. Overrides are persisted in `STORAGE_DIR/runtime_settings.json`; unknown fields (including any attempt to send an API key) are rejected. Past batches are not re-evaluated.
- **Verified live on uvicorn (mock mode, temporary storage):** health `ok`; upload of `samples/sample_conveyor.mp4` returned 202 `PENDING`, progress advanced 0 -> 6.2 -> ... -> 99 -> 100, batch completed in ~15 s with 4 products (2 `NON_CONFORME`, 2 `A_VERIFIER`, all `is_mock=true`), crop JPEG, 160-frame annotated MP4, 31-column CSV, JSON report, history and settings update/reject/reset all worked; no API key appeared in any response or the uvicorn log.

## Frontend dashboard (Phases 6–7)

`frontend/` is a React 19 + TypeScript + Vite single-page dashboard that consumes only the Phase 5 REST API. All UI copy is in French; verdict codes stay `CONFORME`, `NON_CONFORME`, `A_VERIFIER`. Phase 7 audited and polished the five pages so that every displayed metric, threshold and upload limit comes from the backend — there are no hardcoded fallback values presented as live data.

- **Stack:** React 19.2.5, TypeScript 5.9.3, Vite 7.3.8. No router library (a small custom hash router: `#/`, `#/upload`, `#/history?status=...`, `#/settings`, `#/inspections/:id`), no chart library (CSS/SVG bars and counters), no CSS framework and no external fonts; `@vitejs/plugin-react` is not used (Vite's built-in esbuild compiles JSX with `jsx: "automatic"`).
- **API layer (`src/api/`):** `types.ts` mirrors the backend Pydantic schemas; `client.ts` wraps `fetch` (JSON endpoints, `ApiError` from the `{"error": {...}}` envelope, `assetUrl` for video/crop URLs, `AbortSignal` support) and XHR for `POST /api/inspections` so the upload shows real progress and can be cancelled; `endpoints.ts` exposes `getHealth`, `getSettings`, `updateSettings`, `getHistory`, `getInspection`, `getProgress`, `getResults`. Relative URLs (`/api/...`) are resolved against `VITE_API_BASE_URL` (default `/api`).
- **Pages:**
  - **Tableau de bord (`#/`)** — KPI cards (inspections, inspected bottles, conformity rate, non-conforming, to verify), verdict distribution bar, recent inspections table, system/Gemini/health panel. Aggregates the newest 100 batches from `GET /api/history` (the UI states the calculation window, e.g. "Calculé sur les 2 dernières inspections (sur 150)"); auto-refreshes every 2.5 s while a batch is `PENDING`/`PROCESSING`. When the history request fails or is loading, the KPI cards show `—` ("Données indisponibles" / "Chargement…") instead of a misleading `0`.
  - **Nouvelle inspection (`#/upload`)** — drag-and-drop or file picker limited to `allowed_video_extensions` and `max_upload_size_mb` returned by `GET /api/settings`, client-side format/size checks against those values only, upload progress bar with cancel, then redirect to the new inspection page (`202` response). If settings could not be loaded, no default formats/size are shown: the dropzone hint says the file is validated by the backend on upload, and the "Seuils actuels" line is hidden.
  - **Inspection (`#/inspections/:id`)** — polls `GET .../progress` every 1 s (1.5 s while queued) and shows the stage stepper (`queued` → `analyzing` → `deciding` → `completed`), frame counters and a progress bar, then switches to results: mock-mode notice, verdict counters, annotated video (`mp4v` fallback notice + open link when the browser cannot decode it), CSV/JSON report links, verdict filter chips, free-text search (track, defect, reasons) and a responsive product grid with crop thumbnails. Clicking a product opens a modal with the crop, verdict, metadata (YOLO confidence as %, sharpness as raw Laplacian variance, crop visibility) and all 7 question probabilities as score bars with threshold markers read from `GET /api/settings`.
  - **Historique (`#/history`)** — paginated table from `GET /api/history` with status filter chips (kept in the hash query), page size selector, refresh button and automatic refresh while active batches are listed.
  - **Paramètres (`#/settings`)** — edit the 3 decision thresholds (accepts `0,75` or `0.75`), client-side validation (0..1, verifier ≤ non-conforming), save only changed fields or reset to defaults; read-only cards for Gemini mode, YOLO, limits and a note that `GEMINI_API_KEY` is configured only in `backend/.env`.
- **Honesty rules in the UI:** whenever the backend reports `is_mock=true`, the dashboard, inspection page, product cards and product modal display a `SIMULATED` / `Simulation` badge; fallback/API-failure products show `A_VERIFIER` with their `decision_source` and `gemini_error_code`; the UI never claims that YOLO detects defects (the product modal labels YOLO confidence as tracking/detection confidence only).
- **No hardcoded production metrics (Phase 7):** `useThresholds()` returns the thresholds exactly as returned by `GET /api/settings`, or `null` while unavailable (no fallback constants). Without them, the dashboard threshold panel shows `—` with "Seuils indisponibles", the product modal states "Seuils de décision indisponibles" and displays raw probabilities only, score bars stay neutral (no ok/warning/danger colouring, no threshold markers) and the upload page hides limits/thresholds. Backend upload error codes (`unsupported_media_type`, `file_too_large`, `empty_file`, `missing_filename`, `upload_failed`) are mapped to French messages while keeping the code and HTTP status visible.
- **Health banner:** the sidebar polls `GET /api/health` every 30 s and shows `API connectée`, `API dégradée` or `API hors ligne`, plus the Gemini mode (`Simulation` / `Live` / `Non configuré`).
- **Unit tests (`npm.cmd test`):** 31 tests via the built-in Node test runner covering French formatting, verdict/defect labels, hash routing, threshold draft parsing/validation/update payloads and inspection list helpers (filtering, counting, polling intervals, pagination, durations).
- **Verified live — Phase 6 (headless Chromium via Playwright against real uvicorn in mock mode with temporary storage + Vite dev server; later re-run in Phase 7):** 31/31 frontend unit tests pass; `tsc --noEmit` and `vite build` succeed; dashboard empty state → upload page (invalid `.txt` rejected client-side, `sample_conveyor.mp4` accepted) → upload redirects to `#/inspections/1` → progress `0 % → ... → 100 %` → 4 product cards (2 `NON_CONFORME`, 2 `À vérifier`, all with `SIMULÉ` badges and loaded crop images) → product modal (7 score bars, metadata, reasons, Escape closes and unlocks scroll) → filters/search → history (status filter in hash, empty state for `FAILED`) → settings (client validation errors, save `0,8 / 0.4 / 0.6`, persisted to `STORAGE_DIR/runtime_settings.json`, survives reload, reset restores defaults and deletes the override file) → dashboard updated (1 inspection, 4 bottles, 2 non-conforming, 2 to verify) → unknown route shows "Page introuvable"; mobile 390 px: 0 px horizontal overflow on dashboard, inspection and modal; 0 console errors, 0 page errors, no API key in any API response, page DOM or log. Because Chromium cannot decode `mp4v`, the annotated video area showed the fallback notice with the link to `/api/inspections/1/video` instead of the inline player.
- **Verified live — Phase 7 (same setup: real uvicorn mock mode with temporary storage + Vite dev server + headless Chromium 156):** pages exercised in the required order — (1) Tableau de bord: real `/api/history`, `/api/health`, `/api/settings` calls, empty-state KPIs from the API, thresholds panel equal to the API values (`≥ 75 % / ≥ 35 % / ≥ 50 %`); (2) Nouvelle inspection: dropzone hint and "Seuils actuels" line match `GET /api/settings`, and intercepting `/api/settings` with `allowed_video_extensions=["mp4"]` + `max_upload_size_mb=5` made the hint, the client-side `.avi` rejection and the >5 Mo rejection follow the API values; real upload of `sample_conveyor.mp4` → 202 → redirect in 0.09 s; (3) Inspection: polling statuses `En cours → Terminé` (progress 0 → 6 → 13 → … → 100 %, 19.3 s), 4 cards matching `/results` (0 conforming, 2 non-conforming, 2 to verify), all SIMULÉ with loaded crops, modal hint/markers from API thresholds (`35 % / 75 %`, clarity `50 %`), 7 score rows, video fallback notice, filters 2/2/4; (4) Historique: row `#1` matches the batch counters from `/api/history`, `FAILED` filter empty state; (5) Paramètres: validation error, save `0,8 / 0.4 / 0.6` → `runtime_settings.json`, dashboard thresholds `≥ 80 % / ≥ 40 % / ≥ 60 %`, modal hint/markers `40 % / 80 % / 60 %`, reset restores `0.75 / 0.35 / 0.5` and deletes the override file; degraded states: `/api/settings` returning 503 → dashboard thresholds all `—` + "Seuils indisponibles", upload shows no default formats/size/thresholds, score bars all neutral without markers, modal says thresholds unavailable; all `/api/*` returning 503 → connection `API hors ligne`, all KPI values `—` with "Données indisponibles", no invented `0`; history `total=150` with 2 loaded batches → KPI hints explicitly say the window ("Calculé sur les 2 dernières inspections (sur 150)", "1 en échec sur les 2 dernières"); backend 415/413 envelopes → French messages with code and HTTP status; 0 console errors and 0 page errors on the main flow, 50 API responses checked, no API key in responses/DOM/logs, no listeners left on ports 8000/5173.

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
| GET | `/api/inspections/{batch_id}/report/csv` | CSV report download (COMPLETED batches only) |
| GET | `/api/inspections/{batch_id}/report/json` | JSON report download (COMPLETED batches only) |
| GET | `/api/history` | Paginated batch list (`page`, `limit` 1-100, optional `status`) |
| GET | `/api/settings` | Effective non-secret settings and Gemini mode |
| POST | `/api/settings` | Update or reset runtime decision thresholds |
| POST | `/api/chat` | Chatbot RAG, avec contexte facultatif de lot et de produit |

Errors use a consistent envelope: `{"error": {"code": "...", "message": "..."}}`. API error codes: `batch_not_found` (404), `product_not_found` (404), `crop_not_available` (404), `video_not_available` (404), `batch_not_completed` (409), `unsupported_media_type` (415), `file_too_large` (413), `empty_file` (400), `missing_filename` (400), `invalid_settings` (422), `processing_unavailable` (503), `upload_failed` (500), `validation_error` (422), plus the generic HTTP codes.

## Known limitations

- Detection is limited to the pretrained COCO `bottle` class; it does not detect caps, labels or defects as objects.
- Track ids come from ByteTrack and can occasionally fragment/skip on missed detections; each finalized id is still inspected at most once.
- Missing crops and Gemini API failures degrade the affected product to `A_VERIFIER`; they are not retried automatically (an operator can reprocess the batch with `allow_reprocess=True`).
- A batch that fails partway may keep products already persisted before the failure; its status is `FAILED` and its counters reflect only those persisted products.
- Best-crop weights and thresholds are initial engineering values, not calibrated on a production dataset.
- Decision thresholds are initial engineering values, not calibrated probabilities.
- Processing runs sequentially on CPU in the MVP (about 0.1 s per 960x540 frame for YOLOv8n on the development machine); throughput is limited by video length and Gemini request delay.
- The job queue is in-memory with one worker: batches left `PENDING`/`PROCESSING` by a server restart are marked `FAILED` (`interrupted: ...`) and must be uploaded again (there is no reprocess endpoint yet).
- `GET /api/inspections/{batch_id}/results` works for any existing batch (partial data while processing); video and reports require `COMPLETED`.
- Runtime threshold overrides live in `STORAGE_DIR/runtime_settings.json`; deleting the file or posting `{"reset": true}` restores the `.env`/default values. Changing thresholds does not re-evaluate stored batches.
- Annotated video is written as MP4 (`mp4v`); Chromium-based browsers cannot decode `mp4v` inline, so the inspection page detects the playback error and shows a notice with an "Ouvrir la vidéo annotée" link (the file can be played in VLC or a compatible system player). The download itself is a standard MP4.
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