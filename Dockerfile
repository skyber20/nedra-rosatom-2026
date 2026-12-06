# syntax=docker/dockerfile:1
FROM node:22-bookworm-slim AS node
WORKDIR /deps
COPY well_processor/package.json well_processor/package-lock.json ./
RUN npm ci --omit=dev --no-audit --no-fund

FROM python:3.12-slim-bookworm AS weights
WORKDIR /app
COPY weights/ weights/
RUN python - <<'PY'
import hashlib
import json
from pathlib import Path

for model in json.loads(Path("weights/manifest.json").read_text())["models"]:
    path = Path(model["file"])
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != model["sha256"]:
        raise SystemExit(f"Invalid checkpoint {path}. Run git lfs install --local, "
                         "then git lfs pull --include='weights/*.pt' and rebuild.")
PY

FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libatomic1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY well_processor/requirements*.txt well_processor/
COPY experiments/well_contacts/requirements*.txt experiments/well_contacts/
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && pip install --no-cache-dir -r experiments/well_contacts/requirements-segformer.txt

COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /deps/node_modules well_processor/node_modules/
COPY --from=weights /app/weights/ weights/
COPY find_wellheads.py ./
COPY experiments/ experiments/
COPY well_processor/ well_processor/
RUN useradd --create-home --uid 10001 nedra \
    && mkdir -p outputs/workbench-jobs \
    && chown nedra:nedra outputs/workbench-jobs
USER nedra
EXPOSE 8765
HEALTHCHECK --interval=10s --timeout=5s --start-period=15s \
    CMD ["python", "-c", "import json, urllib.request; c=json.load(urllib.request.urlopen('http://127.0.0.1:8765/api/capabilities', timeout=3)); assert c['export_available'] and c['scene_available'] and any(m['id']=='unet' and m['available'] for m in c['methods'])"]
CMD ["python", "-m", "well_processor", "serve", "--host", "0.0.0.0", "--port", "8765"]
