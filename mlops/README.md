# MLOps for the Expert Debugger

How data, training, evaluation and promotion are connected around the
[Expert Debugger](../expert-debugger/README.md), at a high level.

> **This folder is a sanitized mock.** The data is synthetic, the names are
> generic, and the services run locally. The code paths, the structure and the
> conventions mirror the real system. The training curves shown are real
> numbers with mock run names.

## Architecture

```mermaid
flowchart LR
    S[Source snapshot<br/>tracker export] --> I[Ingest<br/>freeze + version]
    I --> P

    subgraph P[DVC pipeline - cached stages]
        direction LR
        M[manifest] --> SP[split] --> G[profile<br/>quality gate] --> D[drain3<br/>log templates] --> T[sft2_data<br/>training sets]
    end

    P --> V[(Dataset version<br/>ds-date-hash)]
    V --> R1[MLflow<br/>debugger-data]
    T --> TR[Training<br/>QLoRA on XPU]
    TR --> R2[MLflow<br/>debugger-train]
    R2 --> REG[Model registry<br/>adapter + base id + tags]
    REG --> EV[Evaluation<br/>held-out boards, e2e]
    EV --> GATE{Promotion gate}
    GATE -- pass --> CH[alias: champion]
    GATE -- fail --> R2
    CH --> SRV[Blue / green serving]
    SRV --> MON[Monitoring and drift<br/>Prometheus, Grafana, Evidently]
    MON -- drift or new data --> S
```

| Stage | What it does | Where |
|---|---|---|
| Ingest | Freezes a snapshot of the source data and gives it a content-based version | [pipeline](pipeline) |
| Pipeline | Five cached DVC stages: manifest, split, profile (gate), drain3, training sets | [dvc.yaml](dvc.yaml), [params.yaml](params.yaml) |
| Tracking | One MLflow server, five experiments, enforced tags and descriptions | [mlops](mlops) |
| Registry | Adapters registered with the base model id, lineage tags and aliases | [mlops/register_models.py](mlops/register_models.py) |
| Services | Tracking and tools containers, bound to loopback | [deploy/obs](deploy/obs) |

## How data flows

1. **Snapshot to version.** Every ingest produces an immutable dataset
   version, `ds-<date>-<hash>`. If the pipeline logic changes but the data does
   not, a revision suffix (`-p2`) is added, so the two are never confused.
2. **Pipeline.** DVC caches each stage by its inputs, parameters and code, so
   only what changed is recomputed. Parameters live in one file.
3. **Gate.** The profile stage fails the run when quality rules break, for
   example a cycle that must never be trained on, or too few labelled samples
   in a domain. Nothing downstream starts from a failed version.
4. **Held-out boards.** The newest cycle is kept out of training and used as
   an evaluation board, so scores measure generalisation to new work.
5. **Registration.** The version is logged to MLflow with its row counts,
   split sizes, gate result and drift summary. Training runs reference it by
   tag, so any model can be traced back to its exact data.

![Experiments](docs/img/01-experiments.png)

![Dataset versions](docs/img/02-data-versions.png)

![One dataset version](docs/img/03-data-version-run.png)

## How it is connected and measured

Five experiments separate the questions that are asked about the system:

| Experiment | Question it answers |
|---|---|
| `debugger-data` | Which data version, and is it healthy? |
| `debugger-train` | How did each training run behave? |
| `debugger-e2e` | How does the full chain perform end to end? |
| `debugger-acceptance` | Does a candidate beat the current champion? |
| `debugger-smoke` | Does the deployed chain still work? |

Every run carries a description and the same tags (stage, purpose, dataset
version, git sha, component). An audit script lists runs that break the
convention, and the mock reports `0 offenders`.

![Training runs](docs/img/04-training-runs.png)

![Training charts](docs/img/05-training-charts.png)

### Example: the SFT run

Loss, gradient norm, learning rate and epoch are logged every few steps. The
run below was still training when the screenshot was taken, so its status is
`RUNNING`.

![SFT run overview](docs/img/06-sft2-run-overview.png)

![SFT model metrics](docs/img/07-sft2-model-metrics.png)

Before the full run, short probes (a 16k-sample smoke run, and three probes
A/B/C) check the data path, token lengths and memory headroom. Rows that are
too long are dropped and counted, never silently truncated.

## How it is promoted

1. **Register.** A finished run is registered as a new model version. The
   adapter is stored with the base model id, the dataset version and the
   metrics of the run.
2. **Evaluate.** The candidate runs on the held-out boards and on the full
   chain, compared with the current champion on the same items.
3. **Gate.** Promotion needs a measured gain with a significance check, not
   only a higher number. A tie is not a promotion.
4. **Alias.** The winner gets the `champion` alias. Serving resolves the alias,
   so a rollback is moving the alias back.
5. **Serve.** New versions go live blue/green: the new one is checked while
   the old one still answers, then traffic switches.

![Registered models](docs/img/08-registered-models.png)

![Model version](docs/img/09-model-version.png)

## Monitoring and retraining

- **Metrics and dashboards.** Prometheus scrapes the services and Grafana
  shows latency, errors and throughput.
- **Drift.** Evidently compares each new data version with the previous one
  (schema, label mix, text length). Results are stored with the dataset
  version.
- **Triggers.** New labelled data, drift above a threshold, or a failing smoke
  check start a new ingest, which closes the loop.

All services bind to loopback and use a reserved port block.

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./run_mock.sh          # builds data, pipeline, tracking server, runs and registry
```

The tracking UI is then at `http://127.0.0.1:19111`.

## Notes

- Everything in `mock_source`, `datasets` and `mlruns-mock` is generated and
  not committed.
- Final training numbers and the elbow plot will replace the in-progress run
  once the training finishes.
