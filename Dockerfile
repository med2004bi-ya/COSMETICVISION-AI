# 1. Compilation du frontend React
FROM node:22-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# 2. Backend : FastAPI + YOLOv8n + RAG
FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 \
    APP_ENV=production \
    STORAGE_DIR=/tmp/storage \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    HF_HOME=/srv/hf-cache \
    ANONYMIZED_TELEMETRY=False

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# PyTorch version CPU (pas de GPU sur Cloud Run)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

WORKDIR /srv/backend
COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Poids YOLOv8n (exclus de Git)
ADD https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt ./yolov8n.pt

# Construction de l'index RAG pendant la création de l'image
COPY backend/knowledge ./knowledge
COPY backend/scripts/index_knowledge.py ./scripts/index_knowledge.py
RUN python scripts/index_knowledge.py
ENV HF_HUB_OFFLINE=1

COPY backend/app ./app
COPY --from=frontend /build/dist /srv/frontend/dist

CMD ["sh", "-c", "exec uvicorn app.cloud:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]