# Refinery Hydrogen & Severity Optimization Copilot (MVP)

Advisory refinery copilot with an online-compatible simulator.

This project provides:
- A digital twin-lite hydrogen network simulator (1-minute dynamics, lag/drift/disturbances).
- An OPC-UA server exposing plant-like tags.
- A copilot API that forecasts hydrogen/quality risk and generates advisory-only recommendations.
- A Streamlit dashboard for simulation runs, forecasts, recommendations, and baseline-vs-AI evaluation.
- A training package to generate synthetic datasets, train models, and evaluate optimizer performance.
- A first H2 constraint-risk model based on the 8 key hydrogen balance tags.

## Safety and Scope

This system is **advisory-only** and intended for simulation/demo use.

- No closed-loop control is implemented for real plants.
- Recommendations are constrained by a safety envelope and ramp limits.
- If uncertainty is high or constraints cannot be met, the copilot returns **no safe recommendation**.

## Quickstart

1. Copy env file:

```bash
cp .env.example .env
```

2. Build and run:

```bash
docker-compose up --build
```

3. Open:
- UI: [http://localhost:8501](http://localhost:8501)
- Simulator API: [http://localhost:8001/docs](http://localhost:8001/docs)
- Copilot API: [http://localhost:8002/docs](http://localhost:8002/docs)
- OPC-UA endpoint: `opc.tcp://localhost:4840/refinery/opcua`

## H2 Constraint Risk Model (8 Key Tags)

Key tags flowing simulator -> OPC-UA -> copilot -> UI:
- `H2_Header_Pressure`
- `H2_Production_Flow`
- `H2_Purity`
- `PSA_Recovery`
- `H2_Compressor_Load`
- `H2_Compressor_Limit_Flag`
- `HC_Makeup_H2_Flow`
- `DHT_Makeup_H2_Flow`
- `H2_Purge_Flow` (optional bonus, included)

Train the first risk model:

```bash
make train_h2_risk
```

Model artifact path (default):
- `data/training/artifacts/h2_constraint_risk.joblib`

Metrics written alongside model:
- `data/training/artifacts/h2_constraint_risk.metrics.json`

Risk endpoint:
- `GET /forecast/h2_risk`

Streamlit panel:
- Open UI and go to `H2 Constraint Risk` page.

## Training Pipeline

Generate data, train models, and run evaluation in one command:

```bash
make train-pipeline
```

This pipeline will:
1. Generate synthetic plant data to `data/training/training_dataset.parquet`.
2. Train models and save artifacts to `data/training/artifacts/model_bundle.joblib`.
3. Evaluate forecasting + baseline-vs-AI simulation performance.
4. Save plots under `data/training/plots/`.

Manual step-by-step commands:

```bash
uv run --package refinery-training python -m refinery_training.dataset_generator --config packages/training/config.yaml
uv run --package refinery-training python -m refinery_training.training_pipeline --config packages/training/config.yaml
uv run --package refinery-training python -m refinery_training.evaluation --config packages/training/config.yaml
```

## Makefile Commands

```bash
make format
make lint
make test
make up
make train-pipeline
make sim_up
make train_h2_risk
```

## Architecture

```text
+--------------------------+         +---------------------------+
|      Streamlit UI        | <-----> |      Copilot API          |
|  (run, forecast, eval)   |         |  features/models/optimize |
+------------+-------------+         +-------------+-------------+
             |                                       |
             | REST                                   | OPC-UA read + REST fallback
             v                                       v
+------------+---------------------------------------+-------------+
|              Simulator API + Simulation Engine                   |
|  - 1-min dynamic model                                            |
|  - baseline controller                                             |
|  - episode logging (parquet/csv)                                  |
|  - OPC-UA server (/tags/*, /recommendations/*)                    |
+--------------------------+-----------------------+----------------+
                           |                       |
                           v                       v
                       Local files              OPC-UA clients

Training artifacts path: `data/training/artifacts/`.
If `model_bundle.joblib` is present, copilot loads trained models; otherwise it falls back to heuristic predictors.
```

## Extending This MVP

- Replace simulator datasource with real historian/PI/OPC-UA:
  - Implement a new datasource in `packages/copilot/refinery_copilot/datasource/`.
- Modify objective and weights:
  - `packages/copilot/refinery_copilot/optimize/objective.py`
- Modify safety envelope and hard constraints:
  - `packages/copilot/refinery_copilot/optimize/constraints.py`
  - Runtime updates via `POST /config` in copilot API.
- Modify training randomization, episode length, and model hyperparameters:
  - `packages/training/config.yaml`
- Modify H2 risk model threshold/horizon/window/path:
  - `packages/copilot/refinery_copilot/config.yaml`
- Add new units/tags/schemas:
  - `packages/common/refinery_schemas/schemas.py`
  - `packages/common/refinery_schemas/constants.py`
  - `packages/simulator/refinery_sim/opcua_server.py`

## TODOs (Future Upgrades)

- Multi-horizon MPC-style optimization.
- Better soft sensors with hybrid physics + ML.
- Online learning and model recalibration.
- Richer hydrogen network topology (multiple headers/consumers/recycles).

## Disclaimer

Not for deployment to real refinery process control systems.
Use only for simulation, prototyping, and decision-support research.
