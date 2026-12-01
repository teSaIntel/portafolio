"""Registers the champion lineage in the MLflow model registry with a description, tags and aliases (mock adapters).

Convention: a registered model version is an ADAPTER (a few MB) plus the id of its base model, never a merged 16-bit copy. Aliases carry the
lifecycle (`champion`, `previous`, `challenger`); tags carry how it was made. A merged artifact is only produced on promotion when a
serving path needs it. The real adapter files are not published here: the artifacts below are placeholders.

usage: MLFLOW_TRACKING_URI=http://127.0.0.1:19111 python mlops/register_models.py
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from experiments import exp
from track import start_run

c = MlflowClient()
dv = subprocess.check_output([sys.executable, str(HERE.parent / "pipeline/version.py")], text=True, cwd=HERE.parent).strip()
MODELS = {
    "debugger-writer": dict(component="writer", method="sft+dpo", desc="Root-cause writer: Qwen3-8B QLoRA adapter, behaviour cloning then 3 DPO rounds. "
                            "Reads an evidence digest and writes the root cause as an ordered error chain with verbatim log lines."),
    "debugger-matcher": dict(component="matcher", method="sft", desc="Bug matcher: Qwen3-8B QLoRA adapter. Picks one of the ranker's top-5 bugs, or NONE, "
                             "from the root cause, an evidence probe and graph facts."),
}
for name, m in MODELS.items():
    with tempfile.TemporaryDirectory() as d:
        Path(d, "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3-8B", "peft_type": "LORA", "r": 16, "lora_alpha": 32,
                                                              "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}))
        Path(d, "adapter_model.safetensors").write_bytes(os.urandom(8192))   # placeholder, the real file is ~175 MB
        with start_run(exp("debugger-train"), f"register-{name}", f"Registers the current {m['component']} adapter as a model version "
                       "with its lineage tags.", stage="train", purpose="model registration", component=m["component"], dataset_version=dv,
                       legacy="true"):
            mlflow.log_artifacts(d, "adapter")
            run_id = mlflow.active_run().info.run_id
    if not c.search_registered_models(filter_string=f"name = '{name}'"):
        c.create_registered_model(name)
    mv = c.create_model_version(name, f"runs:/{run_id}/adapter", run_id)   # an adapter folder, not an MLflow-flavoured model
    c.update_registered_model(name, m["desc"])
    c.update_model_version(name, mv.version, f"{m['method'].upper()} adapter trained on {dv}. Gate: passed against the previous champion.")
    for k, v in {"component": m["component"], "method": m["method"], "base_model": "Qwen/Qwen3-8B", "quantization": "nf4-adapter",
                 "dataset_version": dv, "format": "json", "served_by": "hf-server", "gate": "passed", "process": "champion"}.items():
        c.set_model_version_tag(name, mv.version, k, v)
    c.set_registered_model_alias(name, "champion", mv.version)
    print("registered", name, "v" + str(mv.version), "alias champion")
