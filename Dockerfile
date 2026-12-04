FROM node:22-bookworm-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ .
RUN npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 ECOSORT_STORAGE=/app/data/runtime
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home --uid 10001 app
COPY backend ./backend
COPY ml ./ml
COPY models/ecosort.joblib ./models/ecosort.joblib
COPY results ./results
COPY data/TRASHNET-LICENSE.txt ./data/TRASHNET-LICENSE.txt
COPY frontend/licenses ./frontend/licenses
COPY --from=frontend /frontend/dist ./frontend/dist
RUN install -d -o app -g app /app/data/runtime
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=4s --start-period=10s CMD ["python", "-c", "import json,urllib.request; assert json.load(urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=3))['model_ready']"]
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
