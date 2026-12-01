# syntax=docker/dockerfile:1
# Far from Help: one container serving the FastAPI API and the built Vite frontend on the same origin.
#   docker build -t far-from-help .
#   docker run --rm -p 8080:8080 -v ffh-data:/data -e DATA_URL=... far-from-help
# Prepared data (app/data) is NOT baked in: docker/entrypoint.sh installs the bundle from DATA_URL into /data
# (a persistent volume that also holds the writable live/scenarios/jobs SQLite). See docs/DEPLOY.md.
# Behind a TLS-intercepting proxy/antivirus, pass its root CA (PEM) to the npm/pip steps only:
#   docker build --secret id=extra_ca,src=/path/to/root-ca.pem -t far-from-help .

# ---------------------------------------------------------------- frontend
FROM node:20-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -s /run/secrets/extra_ca ]; then export NODE_EXTRA_CA_CERTS=/run/secrets/extra_ca; fi; \
    npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# ---------------------------------------------------------------- runtime
FROM python:3.13-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8080 \
    FFH_DATA_DIR=/data \
    FFH_LIVE=1

# libgomp1: OpenMP runtime xgboost needs; setpriv (util-linux, already in the base) drops root in the entrypoint
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app

WORKDIR /app
COPY docker/requirements-runtime.txt /tmp/requirements-runtime.txt
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -s /run/secrets/extra_ca ]; then \
        cat /etc/ssl/certs/ca-certificates.crt /run/secrets/extra_ca > /tmp/ca.pem && export PIP_CERT=/tmp/ca.pem; \
    fi; \
    pip install -r /tmp/requirements-runtime.txt && rm -f /tmp/requirements-runtime.txt /tmp/ca.pem

# only what the server reads: code, frozen models, Part 7 results (.dockerignore drops the rest)
COPY app/ app/
COPY src/ src/
COPY models/ models/
COPY results/ results/
COPY scripts/fetch_data.py scripts/fetch_data.py
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY --from=web /web/dist web/dist

# app/data -> /data so the unchanged server (ROOT/app/data) and an FFH_DATA_DIR-aware one both find the volume;
# strip CRs in case the script was checked out on Windows with autocrlf
RUN rm -rf app/data && ln -s /data app/data \
    && mkdir -p /data && chown app:app /data \
    && sed -i 's/\r$//' /usr/local/bin/entrypoint.sh && chmod 0755 /usr/local/bin/entrypoint.sh \
    && python -m compileall -q app src

VOLUME ["/data"]
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8080\")}/api/healthz', timeout=4)" || exit 1

# starts as root only to chown the mounted volume, then re-execs itself as the unprivileged `app` user
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
