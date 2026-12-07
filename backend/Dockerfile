FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/ml/src:/app/backend

WORKDIR /app

RUN groupadd -r hemolens && useradd -r -g hemolens hemolens

COPY ml/src /app/ml/src
COPY ml/configs /app/ml/configs
COPY backend /app/backend
COPY frontend/dist /app/frontend/dist

RUN pip install --no-cache-dir numpy pillow pyyaml && \
    mkdir -p /app/backend/data/storage && \
    chown -R hemolens:hemolens /app

USER hemolens

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health')" || exit 1

CMD ["python", "backend/run_prototype.py", "--host", "0.0.0.0", "--port", "8000"]
