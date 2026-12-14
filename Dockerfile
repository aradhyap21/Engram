# Engram API + web UI + background workers in one image.
#
#   docker build -t engram .
#   docker run -p 8000:8000 -e DATABASE_URL=... -e NVIDIA_API_KEY=... engram
#
# Or the whole stack (Postgres + app): docker compose up --build
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ENGRAM_LOG_FORMAT=json

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY backend ./backend
COPY frontend ./frontend
RUN pip install -e . \
    && useradd --system --uid 10001 --home-dir /app engram
USER engram

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"
# --proxy-headers: behind a TLS-terminating proxy the same-origin check sees https://<host>.
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips=*"]
