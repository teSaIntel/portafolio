"""Takes the screenshots used in the README from the mock MLflow UI (headless Chromium).

usage: PLAYWRIGHT_BROWSERS_PATH=<dir> MLFLOW_TRACKING_URI=http://127.0.0.1:19111 python mlops/screenshots.py
Needs: pip install playwright && playwright install chromium
"""
import os
from pathlib import Path

from mlflow import MlflowClient
from playwright.sync_api import sync_playwright

U = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:19111")
OUT = Path(__file__).resolve().parent.parent / "docs/img"
OUT.mkdir(parents=True, exist_ok=True)
c = MlflowClient()
ex = {e.name: e.experiment_id for e in c.search_experiments()}
rid = lambda eid, name: next(r for r in c.search_runs([eid], max_results=200) if r.info.run_name == name).info.run_id
data_runs = sorted(c.search_runs([ex["debugger-data"]]), key=lambda r: r.info.start_time)
D, T = ex["debugger-data"], ex["debugger-train"]
base = rid(T, "sft2-baseline")

# name, hash route, wait ms, full page, optional action
SHOTS = [
    ("01-experiments", "#/experiments", 1500, False, None),
    ("02-data-versions", f"#/experiments/{D}/runs", 2500, False, None),
    ("03-data-version-run", f"#/experiments/{D}/runs/{data_runs[-1].info.run_id}", 3000, True, None),
    ("04-training-runs", f"#/experiments/{T}/runs", 2500, False, None),
    ("05-training-charts", f"#/experiments/{T}/runs", 2500, False, "charts"),
    ("06-sft2-run-overview", f"#/experiments/{T}/runs/{base}", 3000, True, None),
    ("07-sft2-model-metrics", f"#/experiments/{T}/runs/{base}/model-metrics", 4000, True, None),
    ("08-registered-models", "#/models", 2000, False, None),
    ("09-model-version", "#/models/debugger-writer/versions/1", 2500, True, None),
]


def prep(pg):
    """Closes the assistant panel and switches the sidebar to the model-training layout."""
    try:
        pg.get_by_role("button", name="Close").first.click(timeout=1500)
    except Exception:
        pass
    try:
        pg.get_by_text("Model training", exact=True).first.click(timeout=1500)
    except Exception:
        pass
    pg.wait_for_timeout(800)


with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1500, "height": 900})
    for name, route, wait, full, action in SHOTS:
        pg.goto(f"{U}/{route}", wait_until="load")
        pg.wait_for_timeout(1500)
        prep(pg)
        if action == "charts":                             # the chart view of the runs page
            pg.locator("input[type=radio][value=CHART]").evaluate("e => e.click()")
        pg.wait_for_timeout(wait)
        pg.screenshot(path=str(OUT / f"{name}.png"), full_page=full)
        print("saved", name)
    b.close()
