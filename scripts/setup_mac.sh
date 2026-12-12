#!/bin/bash
# Tạo .venv và cài thư viện (chạy 1 lần, hoặc khi requirements đổi).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3.11}"
command -v "$PY" >/dev/null || PY=python3
"$PY" -c 'import sys; assert sys.version_info >= (3, 11), "Cần Python >= 3.11"'
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip --quiet
# --prefer-binary: macOS 13 không có wheel cho bản OpenCV mới nhất -> tránh build từ source (~1 giờ).
.venv/bin/python -m pip install --prefer-binary -r requirements-dev.txt
[ -f .env ] || { cp .env.example .env; echo "Đã tạo .env từ .env.example"; }
echo "Xong. Chạy Studio: scripts/start_studio.sh"
