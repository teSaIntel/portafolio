"""Single source of truth for experiment names, descriptions and tags. Every script gets its experiment id from here:
    from experiments import exp; eid = exp("debugger-data")
Adding an experiment = adding an entry here (description + stage); track.experiment() refuses one without them.
`python mlops/experiments.py` (re)applies the descriptions and tags to the server."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from track import experiment

EXPERIMENTS = {
    "debugger-data": dict(stage="data", description=(
        "One run per dataset version produced by pipeline/ingest.sh (DVC). Run name = dataset_version = git tag data/<version>. "
        "Holds the manifest (one row per run), split counts, profile gate result, exclusions and the boards as artifacts. "
        "Every training or eval run must point at one of these through its dataset_version tag.")),
    "debugger-train": dict(stage="train", description=(
        "Training runs of the debugger models (writer SFT, DPO, GRPO, matcher SFT). Step metrics (loss, grad_norm, lr, DPO accuracy and "
        "margin), params and the adapter as artifact. parent_run_id links a run to the adapter it starts from.")),
    "debugger-e2e": dict(stage="eval", description=(
        "End-to-end eval of a chain on a frozen snapshot: writer RCA -> JSON repair -> ranker shortlist -> matcher. Key metric "
        "total.right = the matcher pick equals the truth on bug runs, sliced by domain and by seen / unseen bug.")),
    "debugger-acceptance": dict(stage="acceptance", description=(
        "A champion job re-run live under MLflow (one card, frozen snapshot, same settings) and compared paired (McNemar + bootstrap CI) "
        "with its backfilled run. Pass = not significantly different.")),
    "debugger-smoke": dict(stage="smoke", description=(
        "Plumbing checks only: proves the trainer container can log params, metrics and a large adapter to the tracking server. "
        "No result here is a model result.")),
}


def exp(name):
    e = EXPERIMENTS[name]
    return experiment(name, e["description"], stage=e["stage"])


if __name__ == "__main__":
    for n in EXPERIMENTS:
        print(n, exp(n))
