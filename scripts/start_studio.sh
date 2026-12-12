#!/bin/bash
# POD Design Extractor: giao diện web + API cho chrome-extension (mặc định http://127.0.0.1:8100).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x .venv/bin/python ] || { echo "[LỖI] Chưa có .venv — chạy scripts/setup_mac.sh trước"; exit 1; }
set -a; [ -f .env ] && . ./.env; set +a
HOST="${POD_HOST:-127.0.0.1}"; PORT="${POD_PORT:-8100}"
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "[LỖI] Cổng $PORT đang bị chiếm. Đặt POD_PORT khác trong .env"; exit 1
fi
echo "POD Design Extractor: http://$HOST:$PORT  (Swagger: /docs) — Ctrl+C để dừng"
[ "${NO_BROWSER:-0}" = "1" ] || (sleep 3 && open "http://$HOST:$PORT") &
exec .venv/bin/python -m uvicorn pod_studio.main:app --host "$HOST" --port "$PORT"
