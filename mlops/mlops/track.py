"""Tracking conventions for every MLflow experiment and run: new ones must always have a description and tags.

Use these helpers instead of mlflow.set_experiment / mlflow.start_run:
    from track import experiment, start_run
    exp = experiment("debugger-acceptance", "What this experiment groups and how to read it", stage="acceptance")
    with start_run(exp, "run-name", "What this run is, its inputs and what it is compared against",
                   stage="acceptance", purpose="...", dataset_version="ds-...", component="chain") as run: ...
Both raise if the description is missing or short or a required tag is empty. `python mlops/audit_tracking.py` lists offenders.
"""
import os, subprocess
import mlflow
from mlflow import MlflowClient

STAGES = ("data", "train", "eval", "acceptance", "smoke", "prompt", "monitoring")
EXP_TAGS = ("stage", "project")
RUN_TAGS = ("stage", "purpose", "dataset_version", "git_sha", "component")
# What the run exercises; "+"-joined for several, e.g. "writer+matcher". Backfilled legacy runs (legacy="true") are exempt.
COMPONENTS = ("data", "agent", "writer", "repair", "ranker", "matcher", "verifier", "critic", "chain", "judge", "prompt")
NOTE = "mlflow.note.content"  # what the UI shows as "Description"
MIN_DESC = 20


def git_sha(repo="."):
    try:
        return subprocess.run(["git", "-C", repo, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return os.environ.get("GIT_SHA", "")


def _check(kind, name, description, tags, required):
    if not description or len(description.strip()) < MIN_DESC:
        raise ValueError(f"{kind} {name}: a description of at least {MIN_DESC} characters is required")
    missing = [k for k in required if not str(tags.get(k) or "").strip()]
    if missing:
        raise ValueError(f"{kind} {name}: required tags missing: {missing}")
    if tags.get("stage") not in STAGES:
        raise ValueError(f"{kind} {name}: stage must be one of {STAGES}")
    if "component" in required and not set(tags["component"].split("+")) <= set(COMPONENTS):
        raise ValueError(f"{kind} {name}: component must be one or more of {COMPONENTS} joined by '+'")


def experiment(name, description, **tags):
    tags = {"project": "debugger-mlops-mock", **{k: str(v) for k, v in tags.items()}}
    _check("experiment", name, description, tags, EXP_TAGS)
    c = MlflowClient()
    e = c.get_experiment_by_name(name)
    eid = e.experiment_id if e else c.create_experiment(name)
    for k, v in {**tags, NOTE: description}.items():
        c.set_experiment_tag(eid, k, v)
    return eid


def start_run(experiment_id, run_name, description, parent_run_id=None, **tags):
    tags = {k: str(v) for k, v in tags.items()}
    tags.setdefault("git_sha", git_sha())
    req = RUN_TAGS if tags.get("legacy") != "true" else tuple(t for t in RUN_TAGS if t != "component")
    _check("run", run_name, description, tags, req)
    return mlflow.start_run(experiment_id=experiment_id, run_name=run_name, description=description, tags=tags,
                            parent_run_id=parent_run_id, nested=parent_run_id is not None)


def audit():
    """(kind, name, problem) for every experiment or run that breaks the convention. Runs tagged legacy=true are reported apart."""
    c, out = MlflowClient(), []
    for e in c.search_experiments():
        if e.name == "Default":
            continue
        t = e.tags
        if len((t.get(NOTE) or "").strip()) < MIN_DESC or any(not t.get(k) for k in EXP_TAGS):
            out.append(("experiment", e.name, "description/tags missing"))
        for r in c.search_runs([e.experiment_id], max_results=5000):
            rt = r.data.tags
            req = RUN_TAGS if rt.get("legacy") != "true" else [k for k in RUN_TAGS if k != "component"]
            miss = [k for k in req if not rt.get(k)] + ([] if len((rt.get(NOTE) or "").strip()) >= MIN_DESC else ["description"])
            if miss:
                out.append(("run" + (" (legacy)" if rt.get("legacy") == "true" else ""), f"{e.name}/{r.info.run_name}", miss))
    return out
