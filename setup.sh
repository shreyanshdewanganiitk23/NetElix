#!/usr/bin/env bash
# NetElix submission — one-time environment setup.
# Run from the submission/ directory: ./setup.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "== NetElix submission setup =="

if [ ! -d venv ]; then
  echo "-- Creating virtual environment (venv/) --"
  "$PYTHON_BIN" -m venv venv
else
  echo "-- venv/ already exists, reusing it --"
fi

# shellcheck disable=SC1091
source venv/bin/activate

echo "-- Installing dependencies from requirements.txt --"
pip install --upgrade pip >/dev/null
pip install -r requirements.txt

if [ ! -f ai_layer/.env ]; then
  echo "-- Creating ai_layer/.env from .env.example (placeholders only) --"
  cp .env.example ai_layer/.env
  echo "   Edit ai_layer/.env and add a real API key to enable LLM narration."
  echo "   The system runs fully without one (deterministic fallback)."
else
  echo "-- ai_layer/.env already exists, leaving it untouched --"
fi

echo ""
echo "Setup complete. Next steps:"
echo "  source venv/bin/activate"
echo "  ./scripts/health_check.py          # verify artifacts + optional LLM connectivity"
echo "  streamlit run ai_layer/app_streamlit.py"
