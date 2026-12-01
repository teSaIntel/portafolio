"""profile stage = quality gate (fails the pipeline) + profile metrics + CHANGELOG vs the previous snapshot."""
import sys, yaml, pandas as pd
from common import RAW, DER, jload, jdump

G = yaml.safe_load(open("params.yaml"))["gate"]
mf = pd.read_parquet(DER / "manifest.parquet")
sp = pd.read_parquet(DER / "splits.parquet")
ing = jload(RAW / "INGEST.json")
mj = jload(DER / "manifest.json")
fail, warn = [], list(ing.get("warnings", []))

need = {"run_id", "cycle", "test_def", "status_reason", "bug_kind", "has_logs", "label_source"}
if need - set(mf.columns):
    fail.append(f"schema: missing columns {sorted(need - set(mf.columns))}")
if mf.run_id.duplicated().any():
    fail.append(f"duplicate run ids: {mf.run_id[mf.run_id.duplicated()].head(5).tolist()}")
bad = sp[sp.excluded & (sp["train"] | sp["eval"])]
if len(bad):
    fail.append(f"{len(bad)} excluded runs still flagged train/eval")
both = sp[sp["train"] & sp["eval"]]
if len(both):
    fail.append(f"{len(both)} runs in train and eval")
for cyc in G["never_train_cycles"]:
    n = int(sp[(sp.cycle == cyc) & (sp["train"] | sp["eval"])].shape[0])
    if n:
        fail.append(f"{n} runs of excluded cycle {cyc} used for train/eval")
if int(mf.in_latest_source.sum()) < ing["sources"]["runs.json"]["rows"] * 0.99:
    fail.append("manifest has fewer runs from the latest source than the source reported")
dom_rate = mf[mf.label_source.notna()].groupby("domain").size()
if len(dom_rate) and dom_rate.min() < G["min_labelled_per_domain"]:
    warn.append(f"domain {dom_rate.idxmin()} has only {int(dom_rate.min())} labelled runs")
ev = sp[sp["eval"] & sp.split.str.startswith("board")]
seen = int(ev.seen_sig.sum())
if len(ev) and seen / len(ev) > G["max_board_seen_sig"]:
    warn.append(f"{seen}/{len(ev)} board runs share a bug with train (seen signature)")
pend = int(sp.split.str.endswith("-pending").sum())
if pend:
    warn.append(f"{pend} board runs link a bug that cannot be checked yet (pending, not in eval)")

hist = sorted((RAW / "history").glob("*.json"))
cur = jload(hist[-1]) if hist else {}
prev = jload(hist[-2]) if len(hist) > 1 else {}
add = sorted(set(cur) - set(prev))
chg = sorted(k for k in set(cur) & set(prev) if cur[k] != prev[k])
gone = mf[~mf.in_latest_source].run_id.tolist()
lines = [f"# Data changelog: {ing['date']} (parent {ing['parent'] or 'none'})", "",
         f"- Runs: {len(mf)} ({len(add)} new, {len(chg)} changed status or bug, {len(gone)} kept but absent from the latest source)",
         f"- Source `runs.json`: {ing['sources']['runs.json']['rows']} rows, fetched {ing['sources']['runs.json']['fetched_at']}",
         f"- Raw logs: {ing['sources']['logs']['total']} runs ({ing['sources']['logs']['added']} added, {ing['sources']['logs']['updated']} updated)"]
lines += ["", "## New runs by cycle", ""] + [f"- {c}: {n}" for c, n in pd.Series([cur[k].split("|")[0] for k in add]).value_counts().items()]
lines += ["", "## Changed status or bug (first 50)", ""] + [f"- {k}: `{prev[k]}` -> `{cur[k]}`" for k in chg[:50]]
lines += ["", "## Gate", ""] + [f"- FAIL: {x}" for x in fail] + [f"- warn: {x}" for x in warn] + (["- pass"] if not fail else [])
(DER / "CHANGELOG.md").write_text("\n".join(lines) + "\n")

jdump({"pass": not fail, "fail": fail, "warn": warn, "runs": len(mf), "new_runs": len(add), "changed_runs": len(chg),
       "absent_from_source": len(gone), "with_logs": int(mf.has_logs.sum()), "fail_runs": int((mf.status_reason == "complete.fail").sum()),
       "labelled": int(mf.label_source.notna().sum()), "train": int(sp["train"].sum()), "eval": int(sp["eval"].sum()),
       "board_seen_sig": seen, "by_cycle": mf.cycle.value_counts().to_dict(), "domain_missing": int(mf.domain.isna().sum()),
       "curated_conflicts": len(mj["curated_conflicts"])}, DER / "profile.json")
print("gate", "PASS" if not fail else "FAIL", fail, warn)
sys.exit(1 if fail else 0)
