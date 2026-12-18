FROM python:3.11-slim AS backend
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY portal/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

FROM backend AS api
COPY portal /app/portal
COPY artifacts/registry/empty.json /app/artifacts/registry/
USER 10001:10001
CMD ["uvicorn", "portal.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

FROM mwader/static-ffmpeg:8.1.2@sha256:33f770f812cbfc3de96c547157fc9faf8bd95a36481753439ffa761045167585 AS media-tools

FROM backend AS worker
COPY --from=media-tools /ffmpeg /ffprobe /usr/local/bin/
RUN ffmpeg -hide_banner -encoders 2>/dev/null | grep -w libx264
COPY portal/requirements-worker.txt /tmp/requirements-worker.txt
RUN pip install --no-cache-dir --timeout 20 -r /tmp/requirements-worker.txt
COPY --from=api /app /app
COPY serving /app/serving
USER 10001:10001
CMD ["python", "-m", "portal.worker"]

FROM api AS visual
COPY --from=media-tools /ffmpeg /ffprobe /usr/local/bin/

FROM node:24-alpine AS frontend
WORKDIR /app
COPY portal/web/package*.json ./
RUN npm ci --no-audit --no-fund
COPY portal/web .
RUN npm run build

FROM nginx:stable-alpine AS web
COPY --from=frontend /app/dist /usr/share/nginx/html
COPY portal/nginx.conf /etc/nginx/conf.d/default.conf
