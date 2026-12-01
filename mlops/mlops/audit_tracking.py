"""Lists every experiment and run that breaks the tracking conventions of mlops/track.py (missing description or required tags)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from track import audit

bad = audit()
for kind, name, problem in bad:
    print(f"{kind:16} {name}: {problem}")
print(f"{len(bad)} offenders")
sys.exit(1 if any(k != "run (legacy)" for k, _, _ in bad) else 0)
