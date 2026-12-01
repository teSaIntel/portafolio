"""Generates a synthetic tracker snapshot: the stand-in for the live sources that production freezes with ingest.py.

Everything here is invented (domains, bugs, runs, log lines, labels, teacher answers). A later --date gives a superset of an earlier one:
run i is always generated from its own seed, only a few old runs change status, so the append-only union, the changelog and the
quality gate can be shown with two snapshots.

usage: python pipeline/make_mock_source.py --date 2026-11-08 --runs 560 --out mock_source
       python pipeline/make_mock_source.py --date 2026-12-01 --runs 800 --out mock_source
"""
import argparse, json, random
from pathlib import Path

DOMAINS = ["power", "memory", "reset", "virtualization", "media", "compute", "fabric", "firmware"]
CYCLES = ["cycle-A", "cycle-B", "cycle-C", "cycle-D"]          # D = newest, used as the held-out board
SIGNATURES = {
    "power": ["gpu{d}: power limit throttle, pkg {n} W", "pmu: voltage rail {h} out of range"],
    "memory": ["gpu{d}: ECC uncorrectable error at {h}", "mem: page fault at {h} in context {n}"],
    "reset": ["gpu{d}: engine reset on rcs0, seqno {h}", "gpu{d}: GT reset requested, retry {n}"],
    "virtualization": ["vf{d}: failed to map BAR {h}", "vf{d}: context banned after {n} faults"],
    "media": ["media{d}: decode timeout after {n} ms", "media{d}: bitstream CRC mismatch {h}"],
    "compute": ["gpu{d}: compute kernel hang, queue {n}", "gpu{d}: watchdog expired, job {h}"],
    "fabric": ["link{d}: training failed, lane {n}", "link{d}: replay count exceeded {h}"],
    "firmware": ["fw: heartbeat lost after {n} s", "fw: firmware load failed, code {h}"],
}
NOISE = ["INFO: iteration {n} passed", "heartbeat ok", "mounting share /mnt/data{d}", "config applied, profile {n}",
         "test step {n} started", "allocating {n} buffers", "perf sample {n} us"]
GENERIC = ["FAIL: test step {n} returned non-zero", "ERROR: timeout waiting for test harness"]


def fill(t, r):
    return t.format(d=r.randrange(4), n=r.randrange(1, 4000), h=f"0x{r.randrange(16 ** 6):06x}")


def bugs(rng):
    out = []
    for i in range(1, 41):
        d = DOMAINS[(i - 1) % len(DOMAINS)]
        out.append({"id": f"BUG-{i:04d}", "domain": d, "sig": rng.sample(SIGNATURES[d], 2),
                    "status": "rejected" if i % 17 == 0 else ("fixed" if i % 5 == 0 else "open")})
    return out


def make_run(i, B, tds, date):
    r = random.Random(1000 + i)
    cyc = "cycle-A" if i <= 80 else "cycle-B" if i <= 300 else "cycle-C" if i <= 560 else "cycle-D"   # D only exists in the later snapshot
    td = tds[r.randrange(len(tds))]
    fail = r.random() < 0.72
    pool = [b for b in B if b["domain"] == td["domain"] and (cyc == "cycle-D" or int(b["id"][-4:]) <= 32)]
    new = [b for b in pool if int(b["id"][-4:]) > 32]      # bugs 33-40 first appear in the newest cycle: the unseen-bug slice
    bug = (r.choice(new) if new and cyc == "cycle-D" and r.random() < 0.6 else r.choice(pool)) if fail and r.random() < 0.8 else None
    if bug and i % 37 == 0 and date < "2026-12-01":
        bug = None                                        # linked later: shows up as a changed TR in the changelog
    lines = [fill(r.choice(NOISE), r) for _ in range(r.randrange(6, 14))]
    if fail:
        sig = bug["sig"] if bug else [r.choice(SIGNATURES[td["domain"]])]
        lines += [fill(s, r) for s in sig] + [fill(r.choice(GENERIC), r)]
        if r.random() < 0.25:
            lines.append(fill(r.choice(GENERIC), r))
    r.shuffle(lines)
    ts = lambda k, l: f"[{k * 1.37 + r.random():10.6f}] {l}"
    dmesg = [ts(k, l) for k, l in enumerate(lines) if k % 2]
    exe = [l for k, l in enumerate(lines) if not k % 2]
    row = {"id": f"run-{i:06d}", "test_cycle": f"validation.{cyc}", "parent_id": td["id"],
           "hierarchy_path": f"root.{td['id']}.{cyc}", "status": "complete",
           "status_reason": "complete.fail" if fail else "complete.pass", "configuration": f"cfg-{r.randrange(5)}",
           "build_url": f"https://ci.example.invalid/job/{i}", "bug": {"id": bug["id"], "title": f"[{bug['domain']}] {bug['sig'][0][:40]}"} if bug else None}
    return row, {"execlog": [{"text": t} for t in exe], "dmesg": [{"text": t} for t in dmesg]}, bug, lines, td


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--date", required=True)
    a.add_argument("--runs", type=int, default=420)
    a.add_argument("--out", default="mock_source")
    o = a.parse_args()
    rng = random.Random(7)
    B = bugs(rng)
    tds = [{"id": f"TD-{i:03d}", "domain": DOMAINS[i % len(DOMAINS)], "title": f"test definition {i}"} for i in range(1, 33)]
    out = Path(o.out)
    for d in ("tracker", "logs", "labels", "teacher"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rows, cur, teach = [], [], []
    for i in range(1, o.runs + 1):
        row, log, bug, lines, td = make_run(i, B, tds, o.date)
        rows.append(row)
        if i % 9:                                          # ~89% of runs have raw logs
            (out / "logs" / f"{row['id']}.json").write_text(json.dumps(log))
        cyc = row["test_cycle"].rsplit(".", 1)[-1]
        if cyc != "cycle-D" and row["status_reason"] == "complete.fail":
            h = int(row["id"][-3:]) % 10
            split = "train" if h < 7 else ("val" if h < 9 else "test")
            cur.append({"run": row["id"], "split": split, "cls": "bug" if bug else "none", "truth": bug["id"] if bug else "NONE"})
            if split == "train" and bug and i % 4:
                ev = [l for l in lines if bug["sig"][0].split("{")[0][:12] in l][:2] or lines[:1]
                prompt = f"Debug failed run {row['id']} (domain {td['domain']}).\nLog excerpt:\n" + "\n".join(lines[:16])
                src = "teacher-a" if i % 3 else "teacher-b"
                if src == "teacher-b":                     # the expert-preload prompt kind
                    prompt = f"Expert preload (lines new versus a known-good run):\n" + "\n".join(ev) + "\n" + prompt
                ans = {"failure_mechanism": f"{bug['domain']} fault: {bug['sig'][0].split(':')[-1].strip()[:50]}", "component": bug["domain"],
                       "error_chain": [{"line": l, "role": "origin" if k == 0 else "symptom"} for k, l in enumerate(ev)],
                       "evidence": [{"line": l} for l in ev] + ([{"line": "line not in the prompt"}] if i % 11 == 0 else []),
                       "sighting": bug["id"], "confidence": 0.8}
                teach.append({"run": row["id"], "src": src, "right": True if i % 13 else False,
                              "messages": [{"content": prompt}, {"content": json.dumps(ans)}]})
    (out / "tracker/runs.json").write_text(json.dumps({"fetched_at": f"{o.date}T06:00:00Z", "rows": rows}))
    (out / "tracker/test_defs.json").write_text(json.dumps({"rows": tds}))
    (out / "tracker/bug_desc.json").write_text(json.dumps({"items": {b["id"]: {"title": f"[{b['domain']}] {b['sig'][0][:40]}", "status": b["status"]} for b in B}}))
    (out / "labels/curated.jsonl").write_text("\n".join(json.dumps(c) for c in cur) + "\n")
    (out / "teacher/rows.jsonl").write_text("\n".join(json.dumps(t) for t in teach) + "\n")
    print(f"mock snapshot {o.date}: {len(rows)} runs, {len(cur)} curated labels, {len(teach)} teacher rows -> {out}")


if __name__ == "__main__":
    main()
