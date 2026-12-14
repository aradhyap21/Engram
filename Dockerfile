# Engram API + web UI. The same image runs hosted or self-hosted: all state is
# in Postgres (DATABASE_URL), and every external service is a setting.
#
#   docker build -t engram .
#   docker run -p 8000:8000 --env-file .env engram
#
# or `docker compose up` for the API with a local Postgres (docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ENGRAM_LOG_FORMAT=json

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY pyproject.toml README.md ./
RUN mkdir backend && touch backend/__init__.py && pip install . && pip uninstall -y engram

COPY backend ./backend
COPY frontend ./frontend
RUN pip install --no-deps -e . \
    && useradd --create-home --uid 10001 engram \
    && chown -R engram /app/backend
USER engram

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

# --proxy-headers: behind a TLS-terminating proxy the same-origin check sees
# https://<host>. Set FORWARDED_ALLOW_IPS to your proxy's address in production.
CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips=\"${FORWARDED_ALLOW_IPS:-127.0.0.1}\" --no-access-log"]
