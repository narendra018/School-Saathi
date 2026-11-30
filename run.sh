#!/usr/bin/env bash
# Start SchoolSaathi (macOS / Linux). Needs Python 3.11+.
set -e
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "Python 3.11+ is not installed. Get it from python.org."; exit 1; }
python3 -c 'import sys; sys.exit(0 if sys.version_info[:2] >= (3, 11) else 1)' || { echo "Your Python is older than 3.11. Install a newer one from python.org."; exit 1; }
[ -d .venv ] || { echo "Creating a private Python environment..."; python3 -m venv .venv; }
. .venv/bin/activate
echo "Installing libraries. The first time takes 2 to 5 minutes."
pip install -r requirements.txt
pip install shap || echo "SHAP could not be installed. The site still works without it."
echo "Starting SchoolSaathi. The first start trains the models (about a minute)."
echo "When you see 'Uvicorn running', open http://127.0.0.1:8000"
exec uvicorn server.main:app --host 127.0.0.1 --port 8000
