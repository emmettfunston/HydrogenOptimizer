from __future__ import annotations

import numpy as np
import pandas as pd

from refinery_schemas.schemas import Forecast

from .feature_frame import build_feature_frame


def forecast_h2(df: pd.DataFrame, horizon_minutes: int = 240, model_bundle: dict | None = None) -> Forecast:
    if df.empty:
        z = [0.0] * horizon_minutes
        return Forecast(
            ts=pd.Timestamp.utcnow().to_pydatetime(),
            horizon_minutes=horizon_minutes,
            metric="H",
            p10=z,
            p50=z,
            p90=z,
            risk_probability=1.0,
            uncertainty_score=1.0,
        )

    hist = df["H"].tail(240).to_numpy()
    h_min = float(df["H_min"].iloc[-1])

    if model_bundle:
        feat = build_feature_frame(df).tail(1).reindex(columns=model_bundle["feature_columns"], fill_value=0.0)
        h_preds = np.array([m.predict(feat)[0] for m in model_bundle["h2_inventory_models"]], dtype=float)
        proba = model_bundle["h2_risk_model"].predict_proba(feat)
        classes = getattr(model_bundle["h2_risk_model"], "classes_", np.array([0, 1]))
        if proba.shape[1] == 1:
            risk = float(proba[:, 0][0] if int(classes[0]) == 1 else 0.0)
        else:
            risk_idx = int(np.where(classes == 1)[0][0]) if np.any(classes == 1) else 1
            risk = float(proba[:, risk_idx][0])
        if len(h_preds) < horizon_minutes:
            h_preds = np.pad(h_preds, (0, horizon_minutes - len(h_preds)), mode="edge")
        h_preds = h_preds[:horizon_minutes]
        spread = max(2.0, float(np.std(np.diff(hist)) * 2.5))
        p50 = h_preds.tolist()
        p10 = np.maximum(0.0, h_preds - spread).tolist()
        p90 = np.maximum(0.0, h_preds + spread).tolist()
        unc = float(min(1.0, spread / max(1.0, hist[-1])))
        return Forecast(
            ts=pd.Timestamp.utcnow().to_pydatetime(),
            horizon_minutes=horizon_minutes,
            metric="H",
            p10=p10,
            p50=p50,
            p90=p90,
            risk_probability=risk,
            uncertainty_score=unc,
        )

    d = np.diff(hist) if len(hist) > 2 else np.array([-1.0])
    mu, sig = float(np.mean(d)), float(np.std(d) + 1e-6)

    n_boot = 120
    sims = np.zeros((n_boot, horizon_minutes), dtype=float)
    start = float(hist[-1])
    for i in range(n_boot):
        cur = start
        for t in range(horizon_minutes):
            cur = max(0.0, cur + np.random.normal(mu, sig))
            sims[i, t] = cur

    p10 = np.percentile(sims, 10, axis=0).tolist()
    p50 = np.percentile(sims, 50, axis=0).tolist()
    p90 = np.percentile(sims, 90, axis=0).tolist()
    risk = float((sims.min(axis=1) < h_min).mean())
    unc = float(min(1.0, np.mean(np.array(p90) - np.array(p10)) / max(1.0, start)))

    return Forecast(
        ts=pd.Timestamp.utcnow().to_pydatetime(),
        horizon_minutes=horizon_minutes,
        metric="H",
        p10=p10,
        p50=p50,
        p90=p90,
        risk_probability=risk,
        uncertainty_score=unc,
    )
