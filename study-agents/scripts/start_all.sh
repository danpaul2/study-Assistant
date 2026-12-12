#!/usr/bin/env bash
# Starts specialist (separate process), backend and Streamlit. n8n + Mailpit: `docker compose up -d`.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
mkdir -p data/n8n_files/approved logs && chmod -R 777 data/n8n_files
python -m uvicorn specialist.server:app --host 0.0.0.0 --port "${SPECIALIST_PORT:-9100}" > logs/specialist.out 2>&1 &
echo "specialist pid $!"
python -m uvicorn app.main:app --host "${BACKEND_HOST:-0.0.0.0}" --port "${BACKEND_PORT:-8000}" > logs/backend.out 2>&1 &
echo "backend pid $!"
sleep 3
exec python -m streamlit run frontend/app.py --server.port "${STREAMLIT_PORT:-8501}"
