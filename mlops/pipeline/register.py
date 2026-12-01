"""Log the committed dataset version to MLflow (experiment debugger-data): params, metrics, manifest as input, artifacts."""
import os, subprocess, sys, yaml, mlflow, pandas as pd
from pathlib import Path
from common import RAW, DER, jload

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mlops"))
from experiments import exp
from track import start_run

ver = subprocess.check_output([sys.executable, "pipeline/version.py"], text=True).strip()
sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or os.environ.get("GIT_SHA", "")
md5 = yaml.safe_load(open("datasets/raw.dvc"))["outs"][0]["md5"]
ing, prof, summ = jload(RAW / "INGEST.json"), jload(DER / "profile.json"), jload(DER / "split_summary.json")
mf = pd.read_parquet(DER / "manifest.parquet")
rep_parent, rep_note = os.environ.get("REPROCESS_PARENT", ""), os.environ.get("REPROCESS_NOTE", "")
desc = (f"Tracker snapshot {ing['date']} ({prof['runs']} runs, parent {ing['parent'] or 'none'}"
        + (f"; reprocess of {rep_parent}" if rep_parent else "") + f"); gate {'PASS' if prof['pass'] else 'FAIL'}. "
        f"Note: {rep_note or ing.get('note') or '-'}. Reproduce: git checkout data/{ver} && dvc pull && dvc repro.")
with start_run(exp("debugger-data"), ver, desc, stage="data", purpose="dataset version", component="data", dataset_version=ver,
               git_sha=sha, git_tag=f"data/{ver}", raw_md5=md5, parent_snapshot=ing["parent"] or "", parent_version=rep_parent,
               pipeline_rev=str(yaml.safe_load(open("params.yaml")).get("pipeline_rev", 1)), gate="pass" if prof["pass"] else "fail"):
    mlflow.log_params({"snapshot_date": ing["date"], "source_fetched_at": ing["sources"]["runs.json"]["fetched_at"], "code_git_sha": sha,
                       **{f"split.{k}": str(v) for k, v in yaml.safe_load(open("params.yaml"))["split"].items()},
                       "exclusions": "; ".join(f"{e['match']}: {e['reason']}" for e in yaml.safe_load(open("exclusions.yaml")) or [])})
    mlflow.log_metrics({k: v for k, v in prof.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    mlflow.log_metrics({f"split.{k}": v for k, v in summ["by_split"].items()})
    mlflow.log_metrics({f"cycle.{k}": v for k, v in prof["by_cycle"].items()})
    if (DER / "drain3.json").exists():
        d3 = jload(DER / "drain3.json")
        mlflow.log_params({f"drain3.{k}": str(v) for k, v in yaml.safe_load(open("params.yaml")).get("drain3", {}).items()})
        mlflow.log_metrics({f"drain3.{k}": v for k, v in d3.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        mlflow.log_metrics({f"drain3.match.{k}": v for k, v in (d3.get("match_share") or {}).items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(DER / "drain3.json"), "dataset")
    if (DER / "sft2.json").exists():
        s2 = jload(DER / "sft2.json")
        mlflow.log_metrics({f"sft2.{k}": v for k, v in s2.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        mlflow.log_artifact(str(DER / "sft2.json"), "dataset")
    mlflow.log_input(mlflow.data.from_pandas(mf, source=".dvc-store", name=ver, digest=md5[:12]), context="snapshot")
    for p in ("manifest.json", "profile.json", "split_summary.json", "CHANGELOG.md", "manifest.parquet", "splits.parquet"):
        mlflow.log_artifact(str(DER / p), "dataset")
    for p in (RAW / "INGEST.json", "exclusions.yaml", "params.yaml", "dvc.lock", "datasets/raw.dvc"):
        if Path(p).exists():
            mlflow.log_artifact(str(p), "control")
    if (DER / "boards").exists():
        mlflow.log_artifacts(str(DER / "boards"), "boards")
print("registered", ver)
