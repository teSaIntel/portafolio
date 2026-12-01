"""Stage drain3: mask, then parse every log line with a Drain3 TemplateMiner.

Fit: execlog + dmesg lines of the runs that may train a model (split train or unlabelled, not excluded). Eval runs (val, test, boards)
never shape the templates; they are matched read-only against the frozen miner afterwards.
Outputs (datasets/derived/drain3/):
  state.json         frozen miner (jsonpickle), versioned with the dataset
  templates.parquet  template_id, template, fit_count
  lines.parquet      run_id, source, idx, template_id (-1 = no template), masked line
  drain3.json        metrics: templates, match share per split, top templates (noise candidates)
"""
import json, sys
from pathlib import Path

import jsonpickle
import pandas as pd
import yaml
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

sys.path.insert(0, str(Path(__file__).parent))
from common import DER, RAW, jdump, jload  # noqa: E402

OUT = DER / "drain3"
FIT_SPLITS = ("train", "unlabelled")
SOURCES = ("execlog", "dmesg")

# Specific before generic. Each pattern becomes <NAME> in the template.
MASKS = [
    (r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b", "UUID"),
    (r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b", "TS"),
    (r"\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b", "TS"),
    (r"^\[\s*\d+\.\d+\]", "UPTIME"),
    (r"\b[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\b", "BDF"),
    (r"\b(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b", "MAC"),
    (r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b", "IP"),
    (r"\b0x[0-9a-fA-F]+\b", "HEX"),
    (r"(?<![\w/])(?:/[\w.@+-]+){2,}/?", "PATH"),
    (r"\b(?:pid|tid|PID|TID)[=: ]\s*\d+\b", "PID"),
    (r"\brun-\d{6}\b", "RUNID"),
    (r"\b[0-9a-fA-F]{12,}\b", "HEXID"),
    (r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?:%|[KMGT]i?B|ms|us|ns|s|W|C|MHz|GHz)?(?![\w.])", "NUM"),
]


def miner(params):
    c = TemplateMinerConfig()
    c.drain_sim_th, c.drain_depth, c.drain_max_children = params["sim_th"], params["depth"], params["max_children"]
    c.drain_max_clusters = None
    c.masking_instructions = [MaskingInstruction(p, n) for p, n in MASKS]
    c.mask_prefix, c.mask_suffix = "<", ">"
    c.parametrize_numeric_tokens = True
    c.profiling_enabled = False
    return TemplateMiner(config=c)


def lines(run_id):
    p = RAW / "logs" / f"{run_id}.json"
    if not p.exists():
        return
    rec = jload(p)
    for src in SOURCES:
        for i, e in enumerate(rec.get(src) or []):
            t = ((e.get("text") if isinstance(e, dict) else str(e)) or "").strip()
            if t:
                yield src, i, t[:2000]


def main():
    params = yaml.safe_load(open("params.yaml"))["drain3"]
    sp = pd.read_parquet(DER / "splits.parquet")
    fit = sorted(sp[sp.split.isin(FIT_SPLITS) & ~sp.excluded].run_id)
    tm = miner(params)
    for r in fit:  # sorted order: the miner is order-dependent, so this keeps it deterministic
        for _, _, t in lines(r):
            tm.add_log_message(t)
    clusters = {c.cluster_id: c for c in tm.drain.clusters}
    rows = []
    for r, split in sorted(zip(sp.run_id, sp.split)):
        for src, i, t in lines(r):
            c = tm.match(t, full_search_strategy="fallback")
            rows.append((r, split, src, i, c.cluster_id if c else -1, tm.masker.mask(t)))
    df = pd.DataFrame(rows, columns=["run_id", "split", "source", "idx", "template_id", "masked"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "state.json").write_text(jsonpickle.dumps(tm.drain, keys=True))
    tpl = pd.DataFrame([(k, c.get_template(), c.size) for k, c in sorted(clusters.items())], columns=["template_id", "template", "fit_count"])
    tpl.to_parquet(OUT / "templates.parquet", index=False)
    df.drop(columns="split").to_parquet(OUT / "lines.parquet", index=False)
    share = df.assign(m=df.template_id >= 0).groupby("split").m.mean().round(4).to_dict()
    per_run = df[df.template_id >= 0].groupby("template_id").run_id.nunique()
    top = tpl.set_index("template_id").join(per_run.rename("runs")).sort_values("fit_count", ascending=False).head(30)
    jdump({"params": params, "fit_runs": len(fit), "fit_lines": int(sum(c.size for c in clusters.values())),
           "templates": len(clusters), "lines": len(df), "runs_with_lines": int(df.run_id.nunique()), "match_share": share,
           "match_share_eval": round(float((df[~df.split.isin(FIT_SPLITS)].template_id >= 0).mean()), 4),
           "top_templates": [{"id": int(k), "count": int(r.fit_count), "runs": int(r.runs or 0), "template": r.template[:200]}
                             for k, r in top.iterrows()]}, OUT.parent / "drain3.json")
    print(json.dumps({"templates": len(clusters), "lines": len(df), "match_share": share}))


if __name__ == "__main__":
    main()
