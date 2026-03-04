from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)

from refinery_copilot.models.h2_constraint_risk import build_feature_frame, build_target
from refinery_sim.baseline_policy import conservative_policy
from refinery_sim.env import SimulationEnvironment
from refinery_sim.params import SimParams
from refinery_sim.state import SimAction


def _load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _randomized_params(base: SimParams, rng: np.random.Generator) -> SimParams:
    return replace(
        base,
        S_in_init=float(rng.uniform(14.0, 36.0)),
        d_cr=float(base.d_cr * rng.uniform(0.6, 1.7)),
        d_ht=float(base.d_ht * rng.uniform(0.6, 1.7)),
        d_hx=float(base.d_hx * rng.uniform(0.5, 1.9)),
        eps_prod_sigma=float(rng.uniform(0.01, 0.06)),
    )


def _explore_policy(state, p: SimParams, rng: np.random.Generator) -> SimAction:
    base = conservative_policy(state, p)
    return SimAction(
        s_cr=float(np.clip(base.s_cr + rng.normal(0.0, p.ramp_s * 0.6), 0.0, 1.0)),
        s_ht=float(np.clip(base.s_ht + rng.normal(0.0, p.ramp_s * 0.6), 0.0, 1.0)),
        F_cr=float(np.clip(base.F_cr + rng.normal(0.0, p.ramp_f * 1.1), 0.0, p.F_cr_max)),
        F_ht=float(np.clip(base.F_ht + rng.normal(0.0, p.ramp_f * 1.1), 0.0, p.F_ht_max)),
    )


def _simulate_dataset(episodes: int, episode_minutes: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[pd.DataFrame] = []

    for ep in range(episodes):
        params = _randomized_params(SimParams(), rng)
        env = SimulationEnvironment(params=params, seed=int(rng.integers(1, 1_000_000)), log_dir="/tmp/risk_train")
        for _ in range(episode_minutes):
            env.step(_explore_policy(env.state, env.params, rng))
        df = pd.DataFrame(env.history)
        df["episode_id"] = ep
        rows.append(df)

    return pd.concat(rows, ignore_index=True)


def _build_supervised(df: pd.DataFrame, horizon: int, p_threshold: float) -> tuple[pd.DataFrame, pd.Series]:
    all_x: list[pd.DataFrame] = []
    all_y: list[pd.Series] = []

    for _, g in df.groupby("episode_id"):
        g = g.sort_values("minute")
        feats, feature_cols = build_feature_frame(g)
        y = build_target(g, horizon=horizon, p_threshold=p_threshold)
        work = feats.copy()
        work["y"] = y
        work = work.dropna().reset_index(drop=True)
        all_x.append(work[feature_cols])
        all_y.append(work["y"])

    X = pd.concat(all_x, ignore_index=True)
    y = pd.concat(all_y, ignore_index=True)
    return X, y


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 8-tag H2 constraint risk model")
    parser.add_argument("--config", default="packages/copilot/refinery_copilot/config.yaml")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = _load_config(Path(args.config))["h2_risk"]
    horizon = int(cfg["horizon_minutes"])
    p_threshold = float(cfg["p_threshold"])
    episodes = int(args.episodes or cfg["train_episodes"])
    ep_minutes = int(cfg["episode_minutes"])
    seed = int(args.seed or cfg["random_seed"])

    raw = _simulate_dataset(episodes=episodes, episode_minutes=ep_minutes, seed=seed)
    X, y = _build_supervised(raw, horizon=horizon, p_threshold=p_threshold)

    n = len(X)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)

    X_train, X_val, X_test = X.iloc[:n_train], X.iloc[n_train : n_train + n_val], X.iloc[n_train + n_val :]
    y_train, y_val, y_test = y.iloc[:n_train], y.iloc[n_train : n_train + n_val], y.iloc[n_train + n_val :]

    if len(np.unique(y_train)) < 2:
        calibrated = DummyClassifier(strategy="constant", constant=int(y_train.iloc[0]))
        calibrated.fit(X_train, y_train)
    else:
        base_model = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06, random_state=seed)
        calibrated = CalibratedClassifierCV(base_model, method="sigmoid", cv=3)
        calibrated.fit(X_train, y_train)

    p_raw = calibrated.predict_proba(X_test)
    classes = getattr(calibrated, "classes_", np.array([0, 1]))
    if p_raw.shape[1] == 1:
        p_test = np.array([float(p_raw[i, 0] if int(classes[0]) == 1 else 0.0) for i in range(len(p_raw))])
    else:
        idx = int(np.where(classes == 1)[0][0]) if np.any(classes == 1) else 1
        p_test = p_raw[:, idx]
    y_pred = (p_test >= 0.5).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, p_test)) if len(np.unique(y_test)) > 1 else 0.5,
        "pr_auc": float(average_precision_score(y_test, p_test)),
        "brier": float(brier_score_loss(y_test, p_test)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "threshold": 0.5,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
    }

    model_path = Path(cfg["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": calibrated,
        "feature_columns": X.columns.tolist(),
        "baseline_mean": X_train.mean().to_dict(),
        "p_threshold": p_threshold,
        "horizon_minutes": horizon,
        "metrics": metrics,
    }
    joblib.dump(artifact, model_path)

    metrics_path = model_path.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"saved_model={model_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
