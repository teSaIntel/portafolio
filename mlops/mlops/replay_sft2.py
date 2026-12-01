"""Replays the training history of the writer SFT2 work into the mock MLflow, so the UI shows what the production tracking looks like.

The numbers (losses, learning rate, token statistics, probe results) were copied from the live tracking server into
mlops/replay/sft2_metrics.json; names, tags and the dataset are mock. While the two sft2 runs were still training their history is a
snapshot, and they are left in the RUNNING state with the steps logged so far.

usage: MLFLOW_TRACKING_URI=http://127.0.0.1:19111 python mlops/replay_sft2.py
"""
import json, subprocess, sys, time
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.entities import Metric, Param

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from experiments import exp
from track import NOTE, RUN_TAGS, _check, git_sha

R = json.load(open(HERE / "replay/sft2_metrics.json"))
c = MlflowClient()
dv = subprocess.check_output([sys.executable, str(HERE.parent / "pipeline/version.py")], text=True, cwd=HERE.parent).strip()
rows = pd.read_json(HERE.parent / "datasets/derived/sft2/rows.jsonl", lines=True)
data = mlflow.data.from_pandas(rows[["run_id", "domain", "truth", "src", "kind", "split", "weight", "grounding"]], source=".dvc-store",
                               name=f"sft2-{dv}", digest=dv.split("-")[2])
NOW = int(time.time() * 1000)
H, D = 3600_000, 24 * 3600_000
TRAIN = exp("debugger-train")


def run(name, desc, tags, params, start, source, metrics=None, series=None, dt=60_000, status="FINISHED", dataset=True):
    """Creates a run that started at `start` (ms), logs everything with timestamps spread from there, then closes it or leaves it running."""
    tags = {k: str(v) for k, v in {**tags, "dataset_version": dv, "base_model": "Qwen3-8B", "git_sha": git_sha()}.items()}
    _check("run", name, desc, tags, RUN_TAGS if tags.get("legacy") != "true" else [t for t in RUN_TAGS if t != "component"])
    rid = c.create_run(TRAIN, start_time=int(start), run_name=name,
                       tags={**tags, NOTE: desc, "mlflow.source.name": source, "mlflow.source.type": "JOB", "mlflow.user": "trainer"}).info.run_id
    pts, last = [Metric(k, float(v), int(start), 0) for k, v in (metrics or {}).items()], int(start)
    for k, ps in (series or {}).items():
        for step, v in ps:
            ts = int(start) + int(step) * dt
            last = max(last, ts)
            pts.append(Metric(k, float(v), ts, int(step)))
    c.log_batch(rid, metrics=pts[:900], params=[Param(k, str(v)) for k, v in params.items()])
    for i in range(900, len(pts), 900):
        c.log_batch(rid, metrics=pts[i:i + 900])
    if dataset:
        with mlflow.start_run(run_id=rid):
            mlflow.log_input(data, context="training")
    if status == "RUNNING":
        c.update_run(rid, status="RUNNING")
    else:
        c.set_terminated(rid, "FINISHED", end_time=last + 5 * 60_000)
    return rid


# 1. legacy champion lineage, backfilled from the pre-MLflow run folders (legacy=true is exempt from the component tag)
for key, name, purpose, comp, ago in (("legacy-writer-bc", "writer-bc", "champion lineage: writer behaviour cloning (SFT)", "writer", 26 * D),
                                      ("legacy-writer-dpo", "writer-dpo-r3", "champion lineage: writer DPO round 3", "writer", 22 * D),
                                      ("legacy-matcher-sft", "matcher-sft-v3", "champion lineage: matcher SFT", "matcher", 24 * D)):
    d = R[key]
    run(name, f"Backfilled from the run folder of the {purpose.split(': ')[1]} (custom training loop, before MLflow existed); "
              "only what the loop logged is here.", {"stage": "train", "purpose": purpose, "component": comp, "legacy": "true"},
        d["params"] or {"note": "params not recorded"}, NOW - ago, "src/custom_loop.py", series=d["series"], dt=90_000, dataset=False)

# 2. the 16k-token memory probes and the smoke run
for key, desc, ago in (("probe-A", "arm A: 10k-token rows, chunked attention 1024", 5 * H), ("probe-B", "arm B: same rows, completion-only logits", 4.5 * H),
                       ("probe-C", "arm C: 16k-token rows, chunked attention 1024", 4 * H)):
    d = R[key]
    run(f"sft2-{key}", f"16k probe, {desc}: does one optimizer step fit on a 24 GB card, and at what peak memory.",
        {"stage": "train", "purpose": "16k probe", "component": "writer"}, d["params"], NOW - ago, "train/probe_memory.py",
        metrics=d["final"], dataset=False)
run("sft2-smoke-16k", "Smoke run on the longest rows: checks that a 16k-token epoch fits and that eval loss, peak memory and the adapter reach MLflow.",
    {"stage": "train", "purpose": "smoke", "component": "writer"}, R["smoke-16k"]["params"], NOW - 3 * H, "train/sft2_writer.py",
    metrics=R["smoke-16k"]["final"])

# 3. the two sft2 runs: baseline writer and the expert-preload-only ablation
for key, desc, purpose in (
        ("sft2-baseline", "SFT2 writer baseline: TRL SFTTrainer + Unsloth, Qwen3-8B QLoRA r16, single-turn rows (base and expert-preload "
         "prompts) of the sft2_data stage; compare dev loss and the end-to-end slice floors against the champion.", "SFT2 baseline writer"),
        ("sft2-xp-only", "SFT2 ablation: same recipe, only the expert-preload prompt rows; isolates what the preload adds.",
         "SFT2 ablation: expert preload only")):
    d = R[key]
    p = {**d["params"], "kinds": d["params"]["kinds"].replace("rc10", "base"), "trainer": "trl-sfttrainer+unsloth", "init": "base"}
    run(key, desc, {"stage": "train", "purpose": purpose, "component": "writer"}, p, NOW - 35 * 60_000, "train/sft2_writer.py",
        metrics=d["data"], series=d["series"], status=d["status"] if d["status"] == "RUNNING" else "FINISHED", dt=330_000)
print("replayed", len(R), "histories into", mlflow.get_tracking_uri())
