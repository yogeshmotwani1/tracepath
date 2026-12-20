#!/usr/bin/env bash
# Run both services. Uses Redis Streams if redis-server is installed, else the file-backed log.
set -euo pipefail
cd "$(dirname "$0")/.."
PIDS=()
if command -v redis-server >/dev/null; then
  redis-server --port 6379 --save '' --appendonly no --daemonize no >/dev/null & PIDS+=($!)
  export TRACEPATH_BUS=redis TRACEPATH_REDIS=redis://127.0.0.1:6379/0
  sleep 0.5
else
  export TRACEPATH_BUS=file TRACEPATH_LOG_DIR=${TRACEPATH_LOG_DIR:-var/events}
fi
python -m services.ingest_service & PIDS+=($!)
python -m services.search_service & PIDS+=($!)
trap 'kill "${PIDS[@]}"' EXIT
echo "bus: $TRACEPATH_BUS · ingest on :8001 · search on :8002 (Ctrl-C to stop)"
wait
