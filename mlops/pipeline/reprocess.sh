#!/bin/bash
# Re-run the pipeline on the current raw data after a processing change (bump pipeline_rev in params.yaml first):
# dvc repro (gate) -> push -> MLflow. New raw data goes through pipeline/ingest.sh instead.
# usage: pipeline/reprocess.sh "<what changed>"
set -euo pipefail
NOTE=${1:?note}
cd "$(dirname "$0")/.."
REV=$(python -c "import yaml;print(yaml.safe_load(open('params.yaml'))['pipeline_rev'])")
PREV=$(PIPELINE_REV=$((REV-1)) python pipeline/version.py)
dvc repro
dvc push -q
V=$(python pipeline/version.py)
[ "$V" != "$PREV" ] || { echo "version unchanged ($V): bump pipeline_rev"; exit 1; }
REPROCESS_PARENT=$PREV REPROCESS_NOTE="$NOTE" python pipeline/register.py
echo "dataset version $V"
