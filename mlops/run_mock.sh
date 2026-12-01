#!/bin/bash
# Rebuilds the whole mock from scratch: tracking server, three dataset versions, the sft2 training history and the model registry.
# usage: ./run_mock.sh            (needs the Python environment of requirements.txt on PATH; port 19111 must be free)
set -euo pipefail
cd "$(dirname "$0")"
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-http://127.0.0.1:19111} NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost MLFLOW_DISABLE_AGENT_HINT=1
PORT=${MLFLOW_TRACKING_URI##*:}

# 0. clean state (the mock owns these folders only)
rm -rf mlruns-mock datasets dvc.lock .dvc-store mock_source .dvc/cache
mkdir -p mlruns-mock
sed -i 's/^pipeline_rev: .*# bump/pipeline_rev: 1                    # bump/; s/^  sim_th: 0.5/  sim_th: 0.4/' params.yaml

# 1. tracking server: loopback only, SQLite store, artifacts served through the server
ss -ltnH | awk '{print $4}' | grep -q ":$PORT$" && { echo "port $PORT is busy"; exit 1; }
nohup mlflow server --host 127.0.0.1 --port "$PORT" --backend-store-uri sqlite:///mlruns-mock/mlflow.db \
  --artifacts-destination ./mlruns-mock/artifacts --serve-artifacts > mlruns-mock/server.log 2>&1 &
until curl -s --noproxy '*' "http://127.0.0.1:$PORT/health" | grep -q OK; do sleep 1; done

# 2. dataset versions: first snapshot, a later one that adds the newest cycle, then a reprocess (pipeline_rev 2, same raw data)
python pipeline/make_mock_source.py --date 2026-11-08 --runs 560 --out mock_source
pipeline/ingest.sh 2026-11-08 --note "first mock snapshot"
python pipeline/make_mock_source.py --date 2026-12-01 --runs 800 --out mock_source
pipeline/ingest.sh 2026-12-01 --note "adds the newest cycle, which becomes the held-out board"
sed -i 's/^pipeline_rev: 1 /pipeline_rev: 2 /; s/^  sim_th: 0.4/  sim_th: 0.5/' params.yaml
pipeline/reprocess.sh "drain3 similarity threshold tuned 0.4 -> 0.5, same raw data"

# 3. training history and registry
python mlops/experiments.py
python mlops/replay_sft2.py
python mlops/register_models.py
python mlops/audit_tracking.py
echo "MLflow UI: $MLFLOW_TRACKING_URI"
