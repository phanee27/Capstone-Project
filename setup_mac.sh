#!/usr/bin/env bash
# One-time setup on macOS (Apple Silicon M1-M4). Run from the project folder:  ./setup_mac.sh
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3.12}
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "python3.12 not found. Install it with:  brew install python@3.12   (or set PYTHON=/path/to/python3)"; exit 1
fi
"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel
pip install -r requirements.txt || {
  echo "Retrying PaddlePaddle from the official CPU index ...";
  pip install "paddlepaddle>=3.0" -i https://www.paddlepaddle.org.cn/packages/stable/cpu/ && pip install -r requirements.txt; }
echo
python check_setup.py
echo
echo "Next: copy best_adamw.pth, best.pt and o4_predictor_models.joblib into models/ (see models/README.md),"
echo "then:  source .venv/bin/activate && python app.py     (or: python run_cli.py examples/vertical_bar.png)"
