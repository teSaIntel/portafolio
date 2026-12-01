"""manifest stage: one row per run of the snapshot with cycle, test definition, domain, status, bug, logs and the label source."""
import json, pandas as pd
from common import RAW, DER, jload, jdump, cycle, bug_ref

ing = jload(RAW / "INGEST.json")
rows = jload(RAW / "tracker/runs.json")["rows"]
tds = {r["id"]: r for r in jload(RAW / "tracker/test_defs.json")["rows"]}
bugs = jload(RAW / "tracker/bug_desc.json")["items"]
logs = {p.stem for p in (RAW / "logs").glob("*.json")}

cur, cur_rows, cur_truths = {}, 0, {}
for l in (RAW / "labels/curated.jsonl").read_text().splitlines():
    r = json.loads(l)
    cur_rows += 1
    cur_truths.setdefault(r["run"], set()).add((r["split"], r["cls"], str(r["truth"])))
    cur[r["run"]] = {"curated_split": r["split"], "curated_cls": r["cls"], "curated_truth": str(r["truth"]) or None}

out = []
for r in rows:
    t = r["id"]
    bid, kind, title = bug_ref(r.get("bug"))
    b = bugs.get(bid) if bid else None
    td = tds.get(r.get("parent_id")) or {}
    rec = {"run_id": t, "cycle": cycle(r.get("test_cycle")), "test_def": r.get("parent_id"), "domain": td.get("domain"),
           "status_reason": r.get("status_reason"), "configuration": r.get("configuration"), "has_build": bool(r.get("build_url")),
           "bug_id": bid, "bug_kind": kind, "bug_title": title, "bug_known": b is not None, "bug_status": (b or {}).get("status"),
           "has_logs": t in logs, "first_seen": r.get("_first_seen"), "last_seen": r.get("_last_seen"),
           "in_latest_source": r.get("_last_seen") == ing["date"]}
    rec.update(cur.get(t, {}))
    src = [n for n, ok in (("tracker_link", kind == "bug"), ("tracker_verdict", kind == "none_verdict"), ("curated", t in cur)) if ok]
    rec["label_source"] = ",".join(src) or None
    out.append(rec)

df = pd.DataFrame(out).sort_values("run_id").reset_index(drop=True)
for c in ("curated_split", "curated_cls", "curated_truth"):
    if c not in df:
        df[c] = None
DER.mkdir(parents=True, exist_ok=True)
df.to_parquet(DER / "manifest.parquet", index=False)
jdump({"snapshot_date": ing["date"], "parent": ing["parent"], "code_git_sha": ing["code_git_sha"], "sources": ing["sources"],
       "warnings": ing["warnings"], "curated_rows": cur_rows, "curated_runs": len(cur),
       "curated_conflicts": sorted(t for t, v in cur_truths.items() if len(v) > 1), "runs": len(df),
       "with_logs": int(df.has_logs.sum()), "by_cycle": df.cycle.value_counts().to_dict(),
       "by_label_source": df.label_source.fillna("unlabelled").value_counts().to_dict(),
       "processing": {"manifest": "pipeline/manifest.py", "union": "append-only by run id (ingest.py)", "label_rules": "bug_ref() in pipeline/common.py"}},
      DER / "manifest.json")
print(f"manifest: {len(df)} runs, {int(df.has_logs.sum())} with logs")
