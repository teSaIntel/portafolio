"""Stage sft2_data: single-turn writer SFT rows for the TRL SFTTrainer, built from the frozen sources (datasets/sources).

A row is what the writer sees at inference, one user message and the final root-cause JSON (no tool calls). Two prompt kinds:
  base  the standard digest prompt
  xp    digest prompt with the expert preload (what changed against a known-good run)
Which runs may train comes from the data version (splits.parquet: train and not excluded). Rules (params sft2):
  teacher  src in teacher_srcs, `right` is not False; evidence items not found in the prompt are dropped from the target (a single-turn
           row hides the tool outputs they came from); keep the row if its prompt grounding >= teacher_min_grounding and >= 1 item is left
  per run  at most max_per_run rows per prompt kind (best grounding first), duplicate targets dropped
  dev      bug-grouped holdout (group = truth, NONE -> the run; groups in sha1(seed:group) order fill dev_frac of the runs); domains with
           fewer than dev_min_domain_runs runs stay in train; never selected on the eval splits
  weight   weak-domain upsampling by repetition: ceil(upsample_to / train rows in the domain), clipped to [1, max_repeat] (train only)
Out: datasets/derived/sft2/rows.jsonl {run_id, domain, truth, src, kind, prompt, completion, grounding, weight, split}, sft2.json (stats).
"""
import hashlib, json, math, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from common import DER, jdump  # noqa: E402

SRC = Path("datasets/sources")
OUT = DER / "sft2"
P = yaml.safe_load(open("params.yaml"))["sft2"]
norm = lambda s: " ".join(re.sub(r"[^a-z0-9]+", " ", str(s).lower()).split())


def ev_lines(ans):
    return [e for e in (ans.get("evidence") or []) if (e.get("line") if isinstance(e, dict) else e)]


def found(e, g):
    n = norm(e.get("line") if isinstance(e, dict) else e)[:80]
    return bool(n) and n in g


def grounding(ans, prompt):
    ev, g = ev_lines(ans), norm(prompt)
    return sum(found(e, g) for e in ev) / len(ev) if ev else 0.0


def parse(text):
    try:
        o = json.loads(text[text.find("{"):text.rfind("}") + 1])
        return o if isinstance(o, dict) and o.get("failure_mechanism") else None
    except ValueError:
        return None


sp = pd.read_parquet(DER / "splits.parquet")
T = sp[sp["train"] & ~sp.excluded].set_index("run_id")
drop, rows = Counter(), []
for r in map(json.loads, open(SRC / "teacher/rows.jsonl")):
    if r["src"] not in P["teacher_srcs"]:
        continue
    if r["run"] not in T.index:
        drop["teacher_not_train"] += 1
        continue
    if r["right"] is False:
        drop["teacher_wrong"] += 1
        continue
    prompt, ans = r["messages"][0]["content"], parse(r["messages"][-1]["content"])
    if not ans:
        drop["teacher_no_json"] += 1
        continue
    g0 = grounding(ans, prompt)
    keep = [e for e in ev_lines(ans) if found(e, norm(prompt))]
    if g0 < P["teacher_min_grounding"] or not keep:
        drop["teacher_ungrounded"] += 1
        continue
    rows.append({"run_id": r["run"], "src": r["src"], "kind": "xp" if r["src"] == "teacher-b" else "base", "prompt": prompt,
                 "ans": {**ans, "evidence": keep}, "grounding": round(g0, 3)})

by = defaultdict(list)
for r in rows:
    by[(r["run_id"], r["kind"])].append(r)
rows = []
for key, rs in sorted(by.items()):
    rs.sort(key=lambda r: (-r["grounding"], r["src"]))
    seen, kept = set(), []
    for r in rs:
        h = json.dumps(r["ans"], sort_keys=True)
        if h in seen:
            drop["duplicate_target"] += 1
            continue
        seen.add(h)
        kept.append(r)
    drop["over_max_per_run"] += max(0, len(kept) - P["max_per_run"])
    rows += kept[:P["max_per_run"]]

dom = lambda t: str(T.at[t, "domain"]) if pd.notna(T.at[t, "domain"]) else "unknown"
grp = lambda t: t if str(T.at[t, "truth"]) == "NONE" else str(T.at[t, "truth"])
all_runs = sorted({r["run_id"] for r in rows})
nrun = Counter(dom(t) for t in all_runs)
groups = defaultdict(set)
for t in all_runs:
    if nrun[dom(t)] >= P["dev_min_domain_runs"]:
        groups[grp(t)].add(t)
dev_runs, goal = set(), P["dev_frac"] * len(all_runs)
for g in sorted(groups, key=lambda g: hashlib.sha1(f"{P['dev_seed']}:{g}".encode()).hexdigest()):
    if len(dev_runs) >= goal:
        break
    if len(dev_runs) + len(groups[g]) <= goal * 1.2:
        dev_runs |= groups[g]
for r in rows:
    r["domain"], r["truth"] = dom(r["run_id"]), str(T.at[r["run_id"], "truth"])
    r["split"] = "dev" if r["run_id"] in dev_runs else "train"
per_dom = Counter(r["domain"] for r in rows if r["split"] == "train")
wt = {d: 1 if d == "unknown" else max(1, min(P["max_repeat"], math.ceil(P["upsample_to"] / n))) for d, n in per_dom.items()}
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "rows.jsonl", "w") as fh:
    for r in sorted(rows, key=lambda r: (r["split"], r["run_id"], r["kind"], r["src"])):
        r["weight"] = wt.get(r["domain"], 1) if r["split"] == "train" else 1
        r["completion"] = json.dumps(r.pop("ans"), ensure_ascii=False)
        fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

runs_of = lambda s: {r["run_id"] for r in rows if r["split"] == s}
chars = sorted(len(r["prompt"]) + len(r["completion"]) for r in rows)
stats = {"rows": len(rows), "by_split": dict(Counter(r["split"] for r in rows)), "runs": {s: len(runs_of(s)) for s in ("train", "dev")},
         "by_src": dict(Counter(r["src"] for r in rows)), "by_kind": dict(Counter(r["kind"] for r in rows)),
         "train_rows_by_domain": dict(per_dom), "weight_by_domain": wt,
         "weighted_train_rows": sum(r["weight"] for r in rows if r["split"] == "train"), "dropped": dict(drop),
         "chars_p50": chars[len(chars) // 2] if chars else 0, "chars_max": chars[-1] if chars else 0,
         "grounding_mean": round(sum(r["grounding"] for r in rows) / max(1, len(rows)), 3)}
jdump(stats, DER / "sft2.json")
print(json.dumps(stats, sort_keys=True))
