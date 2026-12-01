"""split stage: assign split, train/eval flags and exclusions (exclusions.yaml), and build the held-out board."""
import hashlib, yaml, pandas as pd
from common import DER, jdump

P = yaml.safe_load(open("params.yaml"))["split"]
EX = yaml.safe_load(open("exclusions.yaml")) or []
df = pd.read_parquet(DER / "manifest.parquet")
EVAL = set(P["eval_splits"])
train_truth = set(df.loc[df.curated_split == "train", "curated_truth"].dropna())


def board_status(r):
    """Failing runs of the newest cycles become board items only with a checked label: a bug that exists and is not rejected, or an
    explicit 'no hardware error' verdict. Links that cannot be checked yet stay pending (eval=false) until a later ingest knows the bug."""
    if r.cycle not in P["board_cycles"] or r.status_reason != "complete.fail":
        return None, None
    if r.bug_kind == "none_verdict":
        return P["board_name"], "NONE"
    if r.bug_kind == "bug":
        if r.bug_known and r.bug_status not in P["bug_rejected_states"]:
            return P["board_name"], r.bug_id
        return P["board_name"] + "-pending", r.bug_id
    return P["board_name"] + "-unlabelled", None


recs = []
for r in df.itertuples():
    if pd.notna(r.curated_split):
        split, truth = r.curated_split, (r.curated_truth if r.curated_cls == "bug" else "NONE")
    else:
        split, truth = board_status(r)
    split = split or "unlabelled"
    rec = {"run_id": r.run_id, "cycle": r.cycle, "domain": r.domain, "split": split, "truth": truth,
           "train": split == "train", "eval": split in EVAL, "excluded": False, "exclusion_reason": None,
           "seen_sig": bool(truth and truth != "NONE" and truth in train_truth)}
    for e in EX:
        if all(str(getattr(r, k, None)) == str(v) for k, v in e["match"].items()):
            rec["excluded"], rec["exclusion_reason"] = True, e["reason"]
            rec["train"], rec["eval"] = rec["train"] and e.get("train", False), rec["eval"] and e.get("eval", False)
    recs.append(rec)
sp = pd.DataFrame(recs)

# Labelled board runs are split by bug between train and the held-out board. Group = bug id (each NONE verdict is its own group).
# Within a domain, groups are ordered by a seeded hash and alternate eval, train, eval, ..., so a domain with one bug stays held out.
# Only runs with logs can train the writer.
if P.get("board_train_frac"):
    has_logs = df.set_index("run_id").has_logs
    b = sp[(sp.split == P["board_name"]) & ~sp.excluded & sp.run_id.map(has_logs).fillna(False)].copy()
    b["group"] = [t if v == "NONE" else v for t, v in zip(b.run_id, b.truth)]
    h = lambda g: hashlib.sha1(f"{P.get('board_train_seed', 0)}:{g}".encode()).hexdigest()
    to_train = set()
    for dom, gd in b.groupby(b.domain.fillna("unknown")):
        groups = sorted(gd.group.unique(), key=h)
        k = int(round(len(groups) * P["board_train_frac"])) if len(groups) > 1 else 0
        to_train |= set(groups[1::2][:k]) if k else set()
    m = sp.run_id.isin(b[b.group.isin(to_train)].run_id)
    sp.loc[m, "split"], sp.loc[m, "train"], sp.loc[m, "eval"] = "train", True, False
    print(f"board split: {int(m.sum())} {P['board_name']} runs -> train ({len(to_train)} groups)")
sp.to_parquet(DER / "splits.parquet", index=False)

mf = df.set_index("run_id")
(DER / "boards").mkdir(parents=True, exist_ok=True)
for bname in sorted({s for s in sp.split if s in EVAL and s.startswith("board")}):
    items = [{"run_id": x.run_id, "bug": x.truth, "domain": x.domain, "test_def": mf.at[x.run_id, "test_def"], "cycle": x.cycle,
              "seen_sig": x.seen_sig} for x in sp[(sp.split == bname) & sp["eval"]].itertuples()]
    jdump(items, DER / "boards" / bname / "items.json")

summ = {"by_split": sp.split.value_counts().to_dict(), "train": int(sp["train"].sum()), "eval": int(sp["eval"].sum()),
        "excluded": int(sp.excluded.sum()), "excluded_by_reason": sp[sp.excluded].exclusion_reason.value_counts().to_dict(),
        "eval_by_split": sp[sp["eval"]].split.value_counts().to_dict(),
        "boards_seen_sig": sp[sp["eval"] & sp.split.str.startswith("board")].groupby("split").seen_sig.sum().astype(int).to_dict()}
jdump(summ, DER / "split_summary.json")
print("split:", summ["eval_by_split"], "train", summ["train"], "excluded", summ["excluded"])
