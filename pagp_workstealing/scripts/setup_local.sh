#!/usr/bin/env bash
# One-shot local setup + run (Linux / WSL / macOS). Run from anywhere:  bash scripts/setup_local.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
if [ ! -d .venv ]; then
  echo "== creating virtual environment (.venv)"
  "$PY" -m venv .venv
fi
source .venv/bin/activate
echo "== installing requirements"
python -m pip install --upgrade pip -q
python -m pip install -r requirements.txt -q

echo "== 1/3 correctness tests"
python -m pytest -q tests

echo "== 2/3 quick benchmark (results/)"
python -m experiments.run_benchmarks --quick

echo "== 3/3 real CPU benchmark (results/real_cpu_bench.csv)"
python -m experiments.real_cpu_bench --nodes 50000 --repeats 2

echo
echo "Done. Start the frontend with:"
echo "  source .venv/bin/activate && python -m http.server 8000"
echo "  then open http://localhost:8000/frontend/"
