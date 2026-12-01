#!/bin/sh
# Container start: (as root) make the data volume writable for `app`, drop privileges, install the data bundle
# from DATA_URL if it is missing or changed, then run uvicorn on $PORT. Any arguments replace the uvicorn command.
set -eu

DATA_DIR="${FFH_DATA_DIR:-/data}"
APP_USER=app

if [ "$(id -u)" = "0" ]; then
    mkdir -p "$DATA_DIR"
    # fresh Fly/Render volumes are root-owned: hand the volume to the app user only when it cannot write there,
    # then drop root for good
    if ! setpriv --reuid="$APP_USER" --regid="$APP_USER" --init-groups test -w "$DATA_DIR"; then
        chown -R "$APP_USER:$APP_USER" "$DATA_DIR"
    fi
    exec setpriv --reuid="$APP_USER" --regid="$APP_USER" --init-groups --inh-caps=-all "$0" "$@"
fi

python /app/scripts/fetch_data.py --data-dir "$DATA_DIR"

if [ "$#" -gt 0 ]; then
    exec "$@"
fi

# one worker: the live poller is an in-process thread writing one SQLite file; more workers would poll twice
exec uvicorn app.server:app \
    --host 0.0.0.0 \
    --port "${PORT:-8080}" \
    --workers 1 \
    --proxy-headers \
    --forwarded-allow-ips '*' \
    --timeout-graceful-shutdown 20
