#!/bin/bash
# The one entry point for new data: freeze sources -> dvc add -> dvc repro (gate) -> dvc push -> MLflow.
# usage: pipeline/ingest.sh <YYYY-MM-DD> [ingest.py options...]       env: COMMIT=1 also commits and tags data/<version>
# Production runs the same steps inside the tools container on the shared tracking network; here it runs in the local venv.
set -euo pipefail
cd "$(dirname "$0")/.."
D=$1; shift
python pipeline/ingest.py --date "$D" "$@"
dvc add -q datasets/raw datasets/sources
dvc repro
dvc push -q
V=$(python pipeline/version.py)
if [ "${COMMIT:-0}" = 1 ]; then
  git add datasets/raw.dvc datasets/sources.dvc dvc.lock datasets/derived .dvc
  git commit -q -m "data: $V" -m "$(sed -n 3p datasets/derived/CHANGELOG.md)"
  git tag -f "data/$V"
fi
python pipeline/register.py
echo "dataset version $V"
