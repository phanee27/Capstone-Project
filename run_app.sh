#!/usr/bin/env bash
# Start the web app:  ./run_app.sh   then open http://127.0.0.1:7860
cd "$(dirname "$0")"
source .venv/bin/activate
python app.py
