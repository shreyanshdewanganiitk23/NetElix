#!/usr/bin/env bash
# Launch the Streamlit prototype. Run from the submission/ directory:
#   ./scripts/run_app.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [ -d venv ]; then
  # shellcheck disable=SC1091
  source venv/bin/activate
fi

if ! python -c "import streamlit" >/dev/null 2>&1; then
  echo "ERROR: streamlit is not installed. Run ./setup.sh first (or: pip install -r requirements.txt)." >&2
  exit 1
fi

echo "Launching the NetElix prototype UI..."
echo "(Ctrl+C to stop. If running over SSH, forward the port Streamlit prints.)"
exec python -m streamlit run ai_layer/app_streamlit.py
