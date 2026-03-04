from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error
try:
    from xgboost import XGBClassifier, XGBRegressor
except Exception:  # pragma: no cover
    XGBClassifier = None
    XGBRegressor = None


FEATURE_COLS = [
    "H_inventory",
    "H2_production",
    "H2_consumption_cracker",
    "H2_consumption_treater",
    "severity_cracker",
    "severity_treater",
    "feed_cracker",
    "feed_treater",
    "catalyst_activity_cracker",
    "catalyst_activity_treater",
    "fouling_factor",
    "quality_true",
    "quality_lab",
    "energy_cost",
    "dH",
    "balance",
    "rolling_H_15",
    "rolling_balance_15",
]


@dataclass
class SplitData:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_risk_train: np.ndarray
    y_risk_val: np.ndarray
    y_risk_test: np.ndarray
    y_quality_train: np.ndarray
    y_quality_val: np.ndarray
    y_quality_test: np.ndarray
    y_h_train: np.ndarray
    y_h_val: np.ndarray
    y_h_test: np.ndarray


def _load_config(config_path: str | Path) -> dict:
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))


def _build_features(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    work = df.sort_values(["episode_id", "minute"]).copy()
    work["quality_lab"] = work["quality_lab"].ffill().bfill()
    work["dH"] = work.groupby("episode_id")["H_inventory"].diff().fillna(0.0)
    work["balance"] = work["H2_production"] - (work["H2_consumption_cracker"] + work["H2_consumption_treater"])
    work["rolling_H_15"] = (
        work.groupby("episode_id")["H_inventory"].rolling(15, min_periods=1).mean().reset_index(level=0, drop=True)
    )
    work["rolling_balance_15"] = (
        work.groupby("episode_id")["balance"].rolling(15, min_periods=1).mean().reset_index(level=0, drop=True)
    )

    future_min = (
        work.groupby("episode_id")["H_inventory"]
        .transform(lambda s: s.shift(-1).rolling(horizon, min_periods=1).min())
    )
    work["y_risk"] = (future_min < work["H_min"]).astype(int)

    work["y_quality"] = work["quality_true"]

    y_h_cols = []
    for h in range(1, horizon + 1):
        col = f"y_h_{h}"
        work[col] = work.groupby("episode_id")["H_inventory"].shift(-h)
        y_h_cols.append(col)

    for col in FEATURE_COLS:
        if col not in work:
            work[col] = 0.0
    work[FEATURE_COLS] = (
        work.groupby("episode_id")[FEATURE_COLS]
        .transform(lambda x: x.ffill().bfill())
        .fillna(0.0)
    )

    work = work.dropna(subset=y_h_cols + ["y_risk", "y_quality"]).reset_index(drop=True)
    return work


def _split_by_episode(work: pd.DataFrame, cfg: dict, horizon: int) -> SplitData:
    episodes = sorted(work["episode_id"].unique().tolist())
    rng = np.random.default_rng(int(cfg["training"]["random_seed"]))
    rng.shuffle(episodes)

    n_total = len(episodes)
    n_test = max(1, int(n_total * float(cfg["training"]["test_size"])))
    n_val = max(1, int(n_total * float(cfg["training"]["val_size"])))

    test_eps = set(episodes[:n_test])
    val_eps = set(episodes[n_test : n_test + n_val])
    train_eps = set(episodes[n_test + n_val :])

    train = work[work["episode_id"].isin(train_eps)]
    val = work[work["episode_id"].isin(val_eps)]
    test = work[work["episode_id"].isin(test_eps)]

    y_h_cols = [f"y_h_{h}" for h in range(1, horizon + 1)]

    return SplitData(
        X_train=train[FEATURE_COLS],
        X_val=val[FEATURE_COLS],
        X_test=test[FEATURE_COLS],
        y_risk_train=train["y_risk"].to_numpy(),
        y_risk_val=val["y_risk"].to_numpy(),
        y_risk_test=test["y_risk"].to_numpy(),
        y_quality_train=train["y_quality"].to_numpy(),
        y_quality_val=val["y_quality"].to_numpy(),
        y_quality_test=test["y_quality"].to_numpy(),
        y_h_train=train[y_h_cols].to_numpy(),
        y_h_val=val[y_h_cols].to_numpy(),
        y_h_test=test[y_h_cols].to_numpy(),
    )


def train_models(config_path: str | Path = "packages/training/config.yaml") -> dict[str, Path]:
    cfg = _load_config(config_path)
    dataset_path = Path(cfg["data"]["output_parquet"])
    horizon = int(cfg["training"]["horizon_minutes"])

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    df = pd.read_parquet(dataset_path)
    work = _build_features(df, horizon=horizon)
    split = _split_by_episode(work, cfg, horizon)

    hp = cfg["model_hyperparameters"]
    if XGBClassifier and XGBRegressor:
        h2_risk_model = XGBClassifier(
            n_estimators=int(hp["n_estimators"]),
            max_depth=int(hp["max_depth"]),
            learning_rate=float(hp["learning_rate"]),
            subsample=float(hp["subsample"]),
            colsample_bytree=float(hp["colsample_bytree"]),
            random_state=int(hp["random_state"]),
            eval_metric="logloss",
        )
        reg_factory = lambda seed: XGBRegressor(  # noqa: E731
            n_estimators=int(hp["n_estimators"]),
            max_depth=int(hp["max_depth"]),
            learning_rate=float(hp["learning_rate"]),
            subsample=float(hp["subsample"]),
            colsample_bytree=float(hp["colsample_bytree"]),
            random_state=int(seed),
        )
        model_family = "xgboost"
    else:
        h2_risk_model = GradientBoostingClassifier(random_state=int(hp["random_state"]))
        reg_factory = lambda seed: GradientBoostingRegressor(random_state=int(seed))  # noqa: E731
        model_family = "sklearn_fallback"

    h2_inventory_models = []
    for i in range(horizon):
        m = reg_factory(int(hp["random_state"]) + i)
        m.fit(split.X_train, split.y_h_train[:, i])
        h2_inventory_models.append(m)

    quality_model = reg_factory(int(hp["random_state"]))

    if len(np.unique(split.y_risk_train)) < 2:
        h2_risk_model = DummyClassifier(strategy="constant", constant=int(split.y_risk_train[0]))
    h2_risk_model.fit(split.X_train, split.y_risk_train)
    quality_model.fit(split.X_train, split.y_quality_train)

    val_pred = np.column_stack([m.predict(split.X_val) for m in h2_inventory_models])
    val_rmse = float(np.sqrt(mean_squared_error(split.y_h_val.reshape(-1), val_pred.reshape(-1))))

    artifacts_dir = Path(cfg["data"]["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "feature_columns": FEATURE_COLS,
        "horizon_minutes": horizon,
        "h2_risk_model": h2_risk_model,
        "h2_inventory_models": h2_inventory_models,
        "quality_model": quality_model,
        "validation_h2_rmse": val_rmse,
        "model_family": model_family,
    }
    model_path = artifacts_dir / "model_bundle.joblib"
    joblib.dump(bundle, model_path)

    metadata = {
        "dataset_path": str(dataset_path),
        "model_path": str(model_path),
        "horizon_minutes": horizon,
        "validation_h2_rmse": val_rmse,
        "n_samples": int(len(work)),
    }
    metadata_path = artifacts_dir / "training_metadata.joblib"
    joblib.dump(metadata, metadata_path)

    return {"model_bundle": model_path, "metadata": metadata_path}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train refinery predictive models")
    parser.add_argument("--config", default="packages/training/config.yaml")
    args = parser.parse_args()
    paths = train_models(config_path=args.config)
    print({k: str(v) for k, v in paths.items()})
