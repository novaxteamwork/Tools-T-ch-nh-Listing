#!/bin/bash
# Khởi động lại POD Design Extractor an toàn (chạy nền, log: storage/logs/server.out).
#   1. dừng server đang giữ cổng và CHỜ cổng trống hẳn (server cần vài giây để tắt);
#   2. chạy server mới bằng start_studio.sh;
#   3. chỉ báo OK khi chính tiến trình MỚI đang nghe cổng và API trả lời.
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
HOST="${POD_HOST:-127.0.0.1}"; PORT="${POD_PORT:-8100}"
LOG=storage/logs/server.out
listeners() { lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null; }

old=$(listeners || true)
if [ -n "$old" ]; then
  echo "Dừng server cũ (PID $old) trên cổng $PORT..."
  kill $old 2>/dev/null || true
  for _ in $(seq 1 40); do [ -z "$(listeners)" ] && break; sleep 0.5; done
  if [ -n "$(listeners)" ]; then
    echo "Server cũ chưa tắt sau 20 s → buộc dừng"; kill -9 $(listeners) 2>/dev/null || true; sleep 1
  fi
fi
if [ -n "$(listeners)" ]; then echo "[LỖI] Cổng $PORT vẫn bị chiếm bởi PID $(listeners)"; exit 1; fi

mkdir -p storage/logs
NO_BROWSER=1 nohup ./scripts/start_studio.sh > "$LOG" 2>&1 &
for _ in $(seq 1 60); do
  pid=$(listeners || true)
  if [ -n "$pid" ] && curl -sf -m 2 "http://$HOST:$PORT/api/extension/status" >/dev/null; then
    if [ -n "$old" ] && [ "$pid" = "$old" ]; then sleep 0.5; continue; fi
    echo "OK: POD Design Extractor chạy ở http://$HOST:$PORT (PID $pid) — log: $LOG"
    exit 0
  fi
  sleep 0.5
done
echo "[LỖI] Server không lên sau 30 s. Cuối log $LOG:"; tail -20 "$LOG"; exit 1
