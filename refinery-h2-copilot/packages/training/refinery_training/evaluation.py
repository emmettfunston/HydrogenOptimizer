from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error

from refinery_copilot.optimize.objective import ObjectiveWeights
from refinery_copilot.optimize.solver import solve_action
from refinery_schemas.schemas import ConstraintEnvelope
from refinery_sim.baseline_policy import conservative_policy
from refinery_sim.env import SimulationEnvironment
from refinery_sim.params import SimParams

from .training_pipeline import FEATURE_COLS


def _load_config(config_path: str | Path) -> dict:
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))


def _build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["quality_lab"] = work["quality_lab"].ffill().bfill().fillna(work["quality_true"])
    work["dH"] = work["H_inventory"].diff().fillna(0.0)
    work["balance"] = work["H2_production"] - (work["H2_consumption_cracker"] + work["H2_consumption_treater"])
    work["rolling_H_15"] = work["H_inventory"].rolling(15, min_periods=1).mean()
    work["rolling_balance_15"] = work["balance"].rolling(15, min_periods=1).mean()
    work[FEATURE_COLS] = work.reindex(columns=FEATURE_COLS, fill_value=0.0).fillna(0.0)
    return work


def _predict_with_bundle(bundle: dict, row: pd.DataFrame) -> tuple[float, np.ndarray, float]:
    X = row[bundle["feature_columns"]]
    proba = bundle["h2_risk_model"].predict_proba(X)
    classes = getattr(bundle["h2_risk_model"], "classes_", np.array([0, 1]))
    if proba.shape[1] == 1:
        risk_prob = float(proba[:, 0][0] if int(classes[0]) == 1 else 0.0)
    else:
        risk_idx = int(np.where(classes == 1)[0][0]) if np.any(classes == 1) else 1
        risk_prob = float(proba[:, risk_idx][0])
    h_pred = np.array([m.predict(X)[0] for m in bundle["h2_inventory_models"]], dtype=float)
    q_pred = float(bundle["quality_model"].predict(X)[0])
    return risk_prob, h_pred, q_pred


def _episode_kpis(hist: list[dict]) -> dict:
    return {
        "total_profit": float(sum(x["Pi"] for x in hist)),
        "time_in_hydrogen_scarcity": int(sum(1 for x in hist if x["H2_scarcity"])),
        "quality_violations": int(sum(1 for x in hist if x["offspec"])),
        "energy_cost": float(sum(x["E"] for x in hist)),
    }


def _run_ai_episode(bundle: dict, minutes: int, seed: int) -> dict:
    env = SimulationEnvironment(params=SimParams(), seed=seed, log_dir="/tmp/refinery_training_eval")
    c_env = ConstraintEnvelope()
    weights = ObjectiveWeights()

    history_rows: list[dict] = []
    for _ in range(minutes):
        if len(env.history) < 20:
            action = conservative_policy(env.state, env.params)
            rec = env.step(action)
            history_rows.append(rec)
            continue

        hist = pd.DataFrame(env.history)
        df = pd.DataFrame(
            {
                "H_inventory": hist["H"],
                "H2_production": hist["P"],
                "H2_consumption_cracker": hist["C_cr"],
                "H2_consumption_treater": hist["C_ht"],
                "severity_cracker": hist["s_cr"],
                "severity_treater": hist["s_ht"],
                "feed_cracker": hist["F_cr"],
                "feed_treater": hist["F_ht"],
                "catalyst_activity_cracker": hist["a_cr"],
                "catalyst_activity_treater": hist["a_ht"],
                "fouling_factor": hist["f_hx"],
                "quality_true": hist["S_true"],
                "quality_lab": hist["S_lab"],
                "energy_cost": hist["E"],
            }
        )
        feat = _build_feature_frame(df).tail(1)
        feat = feat.reindex(columns=FEATURE_COLS, fill_value=0.0)

        risk_prob, _, q_pred = _predict_with_bundle(bundle, feat)
        uncertainty = float(min(1.0, 0.2 + risk_prob * 0.5 + max(0.0, q_pred - env.params.S_spec) * 0.05))

        cur = {
            "H": env.state.H,
            "H_max": env.params.H_max,
            "H_min": env.params.H_min,
            "S_spec": env.params.S_spec,
            "s_cr": env.state.s_cr,
            "s_ht": env.state.s_ht,
            "F_cr": env.state.F_cr,
            "F_ht": env.state.F_ht,
            "a_cr": env.state.a_cr,
            "a_ht": env.state.a_ht,
            "f_hx": env.state.f_hx,
            "S_true": float(hist["S_true"].iloc[-1]),
        }

        out = solve_action(cur, c_env, uncertainty=uncertainty, weights=weights)
        if out.feasible and out.x:
            from refinery_sim.state import SimAction

            action = SimAction(**out.x)
        else:
            action = conservative_policy(env.state, env.params)

        rec = env.step(action)
        history_rows.append(rec)

    return {"kpis": _episode_kpis(history_rows), "history": history_rows}


def run_evaluation(config_path: str | Path = "packages/training/config.yaml") -> dict:
    cfg = _load_config(config_path)
    dataset = pd.read_parquet(cfg["data"]["output_parquet"])
    bundle = joblib.load(Path(cfg["data"]["artifacts_dir"]) / "model_bundle.joblib")

    horizon = int(cfg["training"]["horizon_minutes"])

    ds = dataset.sort_values(["episode_id", "minute"]).copy()
    ds_feat = _build_feature_frame(ds)
    for h in range(1, horizon + 1):
        ds_feat[f"y_h_{h}"] = ds_feat.groupby("episode_id")["H_inventory"].shift(-h)
    ds_feat["y_risk"] = (
        ds_feat.groupby("episode_id")["H_inventory"]
        .transform(lambda s: s.shift(-1).rolling(horizon, min_periods=1).min())
        < ds_feat["H_min"]
    ).astype(int)

    eval_df = ds_feat.dropna(subset=[f"y_h_{h}" for h in range(1, horizon + 1)]).tail(30000)
    X = eval_df.reindex(columns=FEATURE_COLS, fill_value=0.0).fillna(0.0)

    risk_pred = bundle["h2_risk_model"].predict(X)
    risk_acc = float(accuracy_score(eval_df["y_risk"], risk_pred))

    h_pred = np.column_stack([m.predict(X) for m in bundle["h2_inventory_models"]])
    h_true = eval_df[[f"y_h_{h}" for h in range(1, horizon + 1)]].to_numpy()
    h_rmse = float(np.sqrt(mean_squared_error(h_true.reshape(-1), h_pred.reshape(-1))))

    q_pred = bundle["quality_model"].predict(X)
    q_mae = float(mean_absolute_error(eval_df["quality_true"], q_pred))

    eval_cfg = cfg["evaluation"]
    n_eps = int(eval_cfg["optimizer_episodes"])
    ep_minutes = int(eval_cfg["optimizer_episode_minutes"])
    seed0 = int(cfg["training"]["random_seed"])

    baseline_kpis = []
    ai_kpis = []
    for i in range(n_eps):
        seed = seed0 + i
        env = SimulationEnvironment(params=SimParams(), seed=seed, log_dir="/tmp/refinery_training_eval")
        env.run_episode(duration_minutes=ep_minutes, policy=conservative_policy)
        baseline_kpis.append(_episode_kpis(env.history))

        ai = _run_ai_episode(bundle, minutes=ep_minutes, seed=seed)
        ai_kpis.append(ai["kpis"])

    baseline_df = pd.DataFrame(baseline_kpis)
    ai_df = pd.DataFrame(ai_kpis)

    plots_dir = Path(cfg["data"]["plots_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)

    # hydrogen balance
    sample = dataset[dataset["episode_id"] == dataset["episode_id"].min()].head(1440)
    plt.figure(figsize=(10, 4))
    plt.plot(sample["minute"], sample["H2_production"], label="Production")
    plt.plot(sample["minute"], sample["H2_consumption_cracker"] + sample["H2_consumption_treater"], label="Consumption")
    plt.title("Hydrogen Balance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "hydrogen_balance.png", dpi=120)
    plt.close()

    # prediction vs actual
    plt.figure(figsize=(10, 4))
    idx = np.arange(min(300, len(h_pred)))
    plt.plot(idx, h_true[: len(idx), 0], label="Actual H+1")
    plt.plot(idx, h_pred[: len(idx), 0], label="Predicted H+1")
    plt.title("Hydrogen Prediction vs Actual")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "prediction_vs_actual.png", dpi=120)
    plt.close()

    # profit comparison
    plt.figure(figsize=(6, 4))
    plt.bar(["baseline", "ai"], [baseline_df["total_profit"].mean(), ai_df["total_profit"].mean()])
    plt.title("Profit Comparison")
    plt.tight_layout()
    plt.savefig(plots_dir / "profit_comparison.png", dpi=120)
    plt.close()

    summary = {
        "hydrogen_forecast_rmse": h_rmse,
        "constraint_prediction_accuracy": risk_acc,
        "quality_prediction_error": q_mae,
        "baseline_mean": baseline_df.mean(numeric_only=True).to_dict(),
        "ai_mean": ai_df.mean(numeric_only=True).to_dict(),
        "plots": {
            "hydrogen_balance": str(plots_dir / "hydrogen_balance.png"),
            "prediction_vs_actual": str(plots_dir / "prediction_vs_actual.png"),
            "profit_comparison": str(plots_dir / "profit_comparison.png"),
        },
    }

    out_path = Path(cfg["data"]["artifacts_dir"]) / "evaluation_summary.joblib"
    joblib.dump(summary, out_path)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained models and optimizer policy")
    parser.add_argument("--config", default="packages/training/config.yaml")
    args = parser.parse_args()
    result = run_evaluation(config_path=args.config)
    print(result)
