from __future__ import annotations

import numpy as np
import pandas as pd

from refinery_schemas.schemas import Forecast

from .feature_frame import build_feature_frame

FEATURES = ["s_ht", "F_ht", "a_ht", "H", "C_ht", "f_hx"]


def _fit_linear(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    X1 = np.c_[np.ones(len(X)), X]
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return beta


def _predict(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    X1 = np.c_[np.ones(len(X)), X]
    return X1 @ beta


def forecast_quality(df: pd.DataFrame, horizon_minutes: int = 180, model_bundle: dict | None = None) -> Forecast:
    if df.empty:
        z = [0.0] * horizon_minutes
        return Forecast(
            ts=pd.Timestamp.utcnow().to_pydatetime(),
            horizon_minutes=horizon_minutes,
            metric="S_true",
            p10=z,
            p50=z,
            p90=z,
            risk_probability=1.0,
            uncertainty_score=1.0,
        )

    work = df.copy()
    for col in FEATURES:
        if col not in work:
            work[col] = 0.0
    work = work.fillna(method="ffill").fillna(method="bfill")

    if "S_lab" in work and work["S_lab"].notna().sum() > 8:
        train = work[work["S_lab"].notna()].tail(1000)
        y = train["S_lab"].to_numpy()
    else:
        train = work.tail(1000)
        y = train["S_true"].to_numpy()

    X = train[FEATURES].to_numpy()
    beta = _fit_linear(X, y)
    pred_train = _predict(beta, X)
    resid = y - pred_train
    sigma = float(np.std(resid) + 0.2)

    x_last = work[FEATURES].iloc[-1].to_numpy(dtype=float)
    base = float(_predict(beta, x_last.reshape(1, -1))[0])
    trend = float((work["S_true"].iloc[-1] - work["S_true"].iloc[-30]) / max(1, min(30, len(work) - 1)))

    p50 = [max(0.0, base + trend * t) for t in range(1, horizon_minutes + 1)]
    p10 = [max(0.0, x - 1.28 * sigma) for x in p50]
    p90 = [max(0.0, x + 1.28 * sigma) for x in p50]

    s_spec = float(work["S_spec"].iloc[-1]) if "S_spec" in work else 10.0

    if model_bundle:
        feat = build_feature_frame(df).tail(1).reindex(columns=model_bundle["feature_columns"], fill_value=0.0)
        base = float(model_bundle["quality_model"].predict(feat)[0])
        trend = float((work["S_true"].iloc[-1] - work["S_true"].iloc[-30]) / max(1, min(30, len(work) - 1)))
        sigma = float(max(0.2, np.std(work["S_true"].tail(180).to_numpy())))
        p50 = [max(0.0, base + trend * t) for t in range(1, horizon_minutes + 1)]
        p10 = [max(0.0, x - 1.28 * sigma) for x in p50]
        p90 = [max(0.0, x + 1.28 * sigma) for x in p50]
        risk = float(np.mean([x > s_spec for x in p90]))
        unc = float(min(1.0, sigma / max(1.0, base)))
        return Forecast(
            ts=pd.Timestamp.utcnow().to_pydatetime(),
            horizon_minutes=horizon_minutes,
            metric="S_true",
            p10=p10,
            p50=p50,
            p90=p90,
            risk_probability=risk,
            uncertainty_score=unc,
        )

    risk = float(np.mean([x > s_spec for x in p90]))
    unc = float(min(1.0, sigma / max(1.0, base)))

    return Forecast(
        ts=pd.Timestamp.utcnow().to_pydatetime(),
        horizon_minutes=horizon_minutes,
        metric="S_true",
        p10=p10,
        p50=p50,
        p90=p90,
        risk_probability=risk,
        uncertainty_score=unc,
    )
