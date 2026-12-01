"""Shared helpers for the data pipeline."""
import hashlib, json, re
from pathlib import Path

RAW = Path("datasets/raw")
DER = Path("datasets/derived")
BUG_ID = re.compile(r"^BUG-\d{4}$")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jload(p):
    return json.loads(Path(p).read_text())


def jdump(obj, p):
    """Deterministic JSON (sorted keys, compact) so identical content gives identical DVC hashes."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")))


def cycle(path: str) -> str:
    return (path or "").rsplit(".", 1)[-1]


def bug_ref(b):
    """(bug_id, kind, title): kind is 'bug' (a tracker id), 'none_verdict' (explicit 'no hardware error'), 'text' or 'none'."""
    if not isinstance(b, dict):
        return None, "none", None
    title = (b.get("title") or "").strip()
    bid = str(b.get("id") or "") or None
    if bid and BUG_ID.match(bid):
        return bid, "bug", title
    if title.lower().startswith("no hw error"):
        return None, "none_verdict", title
    return None, "text", title or None
