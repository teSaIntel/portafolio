"""Ingest: freeze a copy of the sources into datasets/raw and datasets/sources (then `dvc add`).
Append-only: tracker rows, test definitions, bug descriptions and raw logs are unioned with the previous snapshot, so a source that
shrinks never removes runs from the record. Labels and teacher rows are replaced by the latest copy (DVC keeps every version).
In production the sources are the live tracker cache and the log store; here they come from make_mock_source.py."""
import argparse, datetime, os, shutil, sys
from pathlib import Path
from common import RAW, sha256, jload, jdump, cycle, bug_ref

a = argparse.ArgumentParser()
a.add_argument("--date", required=True, help="snapshot date YYYY-MM-DD")
a.add_argument("--src", default="mock_source")
a.add_argument("--max-drop", type=float, default=0.10, help="abort when the source shrank by more than this share")
a.add_argument("--allow-drop", action="store_true")
a.add_argument("--note", default="")
o = a.parse_args()
datetime.date.fromisoformat(o.date)

src = Path(o.src)
prev = jload(RAW / "INGEST.json") if (RAW / "INGEST.json").exists() else None
info = {"date": o.date, "note": o.note, "parent": prev and prev["date"], "code_git_sha": os.environ.get("GIT_SHA", "unknown"),
        "sources": {}, "warnings": []}

new = jload(src / "tracker/runs.json")
n_src = len(new["rows"])
if prev:
    p_src = prev["sources"]["runs.json"]["rows"]
    if p_src and n_src < (1 - o.max_drop) * p_src:
        msg = f"runs.json shrank {p_src} -> {n_src} rows (> {o.max_drop:.0%})"
        if not o.allow_drop:
            sys.exit(f"ABORT: {msg}; rerun with --allow-drop if expected (rows are kept by the union either way)")
        info["warnings"].append(msg)
old = {r["id"]: r for r in jload(RAW / "tracker/runs.json")["rows"]} if (RAW / "tracker/runs.json").exists() else {}
rows = dict(old)
for r in new["rows"]:
    r = dict(r)
    r["_first_seen"] = old.get(r["id"], {}).get("_first_seen", o.date)
    r["_last_seen"] = o.date
    rows[r["id"]] = r
jdump({"fetched_at": new["fetched_at"], "row_count": len(rows), "source_row_count": n_src, "rows": [rows[k] for k in sorted(rows)]},
      RAW / "tracker/runs.json")
info["sources"]["runs.json"] = {"sha256": sha256(src / "tracker/runs.json"), "rows": n_src, "fetched_at": new["fetched_at"]}
info["union_rows"], info["new_runs"] = len(rows), len(set(rows) - set(old))

for f, key in (("test_defs.json", "rows"), ("bug_desc.json", "items")):
    d, out = jload(src / "tracker" / f), RAW / "tracker" / f
    if out.exists():
        o_d = jload(out)
        if key == "rows":
            m = {r["id"]: r for r in o_d["rows"]}
            m.update({r["id"]: r for r in d["rows"]})
            d = {"rows": [m[k] for k in sorted(m)]}
        else:
            d = {"items": {**o_d["items"], **d["items"]}}
    jdump(d, out)
    info["sources"][f] = {"sha256": sha256(src / "tracker" / f)}

dst = RAW / "logs"
dst.mkdir(parents=True, exist_ok=True)
st = {"added": 0, "updated": 0}
for p in sorted((src / "logs").glob("*.json")):
    q = dst / p.name
    if not q.exists():
        st["added"] += 1
    elif sha256(q) != sha256(p):
        st["updated"] += 1
    else:
        continue
    shutil.copyfile(p, q)
st["total"] = len(list(dst.glob("*.json")))
info["sources"]["logs"] = st

(RAW / "labels").mkdir(parents=True, exist_ok=True)
shutil.copyfile(src / "labels/curated.jsonl", RAW / "labels/curated.jsonl")
Path("datasets/sources/teacher").mkdir(parents=True, exist_ok=True)
shutil.copyfile(src / "teacher/rows.jsonl", "datasets/sources/teacher/rows.jsonl")

hist = {}
for k, r in rows.items():
    bid, kind, title = bug_ref(r.get("bug"))
    hist[k] = f"{cycle(r.get('test_cycle'))}|{r.get('status_reason')}|{kind}:{bid or title or ''}"
jdump(hist, RAW / "history" / f"{o.date}.json")
jdump(info, RAW / "INGEST.json")
print(f"ingest {o.date}: source rows {n_src}, union {len(rows)} (+{info['new_runs']}), warnings {len(info['warnings'])}")
