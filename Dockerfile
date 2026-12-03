# syntax=docker/dockerfile:1

# ---- 1. Build the React dashboard -------------------------------------------
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- 2. Python runtime ----------------------------------------------------------
FROM python:3.12-slim
# Build with --build-arg WITH_YOLO=true for camera mode (adds CPU PyTorch + Ultralytics, ~1 GB).
ARG WITH_YOLO=false
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FMS_DATA_DIR=/data
WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-yolo.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && if [ "$WITH_YOLO" = "true" ]; then \
      pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
      && pip install --no-cache-dir -r requirements-yolo.txt ; \
    fi

COPY findmystuff ./findmystuff
COPY config ./config
COPY data/demo ./data/demo
COPY scripts ./scripts
COPY --from=web /web/dist ./frontend/dist

RUN useradd --create-home --uid 1000 fms && mkdir -p /data && chown fms /data
USER fms
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["python", "-m", "findmystuff.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
