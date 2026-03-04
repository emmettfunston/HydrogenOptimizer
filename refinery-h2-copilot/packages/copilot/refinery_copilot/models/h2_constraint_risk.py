from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from refinery_schemas.constants import H2_KEY_TAGS
from refinery_schemas.schemas import ConstraintRiskResponse, FeatureContribution, H2RiskExplanation, H2RiskForecast

RISK_TAGS = list(H2_KEY_TAGS)


def _coerce_tags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in RISK_TAGS:
        if col not in out:
            out[col] = 0.0
    out["H2_Compressor_Limit_Flag"] = out["H2_Compressor_Limit_Flag"].astype(float)
    out = out[RISK_TAGS]
    return out


def build_feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    base = _coerce_tags(df)
    feats = pd.DataFrame(index=base.index)
    feature_cols: list[str] = []

    for col in RISK_TAGS:
        feats[col] = base[col]
        feature_cols.append(col)

        dname = f"{col}_d1"
        feats[dname] = base[col].diff()
        feature_cols.append(dname)

        for w in (5, 15, 30):
            m = f"{col}_mean_{w}"
            s = f"{col}_std_{w}"
            feats[m] = base[col].rolling(w, min_periods=1).mean()
            feats[s] = base[col].rolling(w, min_periods=1).std().fillna(0.0)
            feature_cols.extend([m, s])

        for lag in (5, 15, 30):
            lname = f"{col}_lag_{lag}"
            feats[lname] = base[col].shift(lag)
            feature_cols.append(lname)

    feats = feats.ffill().bfill().fillna(0.0)
    return feats, feature_cols


def build_target(df: pd.DataFrame, horizon: int, p_threshold: float) -> pd.Series:
    pressure = df["H2_Header_Pressure"].astype(float)
    targets = []
    n = len(pressure)
    vals = pressure.to_numpy()
    for i in range(n):
        end = min(n, i + horizon + 1)
        future = vals[i + 1 : end]
        event = int(len(future) > 0 and np.any(future < p_threshold))
        targets.append(event)
    return pd.Series(targets, index=df.index)


def load_h2_risk_model(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        artifact = joblib.load(p)
        required = {"model", "feature_columns", "baseline_mean", "p_threshold", "horizon_minutes"}
        if not required.issubset(set(artifact.keys())):
            return None
        return artifact
    except Exception:
        return None


def _predict_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
    proba = model.predict_proba(X)
    classes = getattr(model, "classes_", np.array([0, 1]))
    if proba.shape[1] == 1:
        v = float(proba[:, 0][0] if int(classes[0]) == 1 else 0.0)
        return np.array([1 - v, v])
    idx = int(np.where(classes == 1)[0][0]) if np.any(classes == 1) else 1
    return np.array([1 - float(proba[:, idx][0]), float(proba[:, idx][0])])


def _local_contributions(model: Any, x: pd.DataFrame, baseline: pd.Series, feature_cols: list[str]) -> list[FeatureContribution]:
    p_ref = _predict_proba(model, x)[1]
    contribs: list[FeatureContribution] = []
    for col in feature_cols:
        x_cf = x.copy()
        x_cf[col] = float(baseline.get(col, 0.0))
        p_cf = _predict_proba(model, x_cf)[1]
        contribs.append(
            FeatureContribution(
                name=col,
                value=float(x.iloc[0][col]),
                contribution=float(p_ref - p_cf),
            )
        )
    contribs.sort(key=lambda c: abs(c.contribution), reverse=True)
    return contribs[:5]


def infer_h2_constraint_risk(
    window_df: pd.DataFrame,
    artifact: dict[str, Any] | None,
    confidence_penalty: float = 0.0,
) -> ConstraintRiskResponse:
    if window_df.empty:
        return ConstraintRiskResponse(
            forecast=H2RiskForecast(
                timestamp=pd.Timestamp.utcnow().to_pydatetime(),
                horizon_min=60,
                p_below_threshold=0.5,
                q_pressure_low={"p10": 0.0, "p50": 0.0, "p90": 0.0},
                confidence=0.0,
            ),
            explanation=H2RiskExplanation(top_features=[], notes=["Insufficient history for risk model."]),
            recommended_actions_stub=["No action: waiting for sufficient data."],
            recent_risk=[],
        )

    p_quant = {
        "p10": float(np.percentile(window_df["H2_Header_Pressure"], 10)),
        "p50": float(np.percentile(window_df["H2_Header_Pressure"], 50)),
        "p90": float(np.percentile(window_df["H2_Header_Pressure"], 90)),
    }

    if artifact is None:
        last = window_df.iloc[-1]
        heuristic = 0.15
        heuristic += 0.55 if bool(last.get("H2_Compressor_Limit_Flag", False)) else 0.0
        heuristic += max(0.0, 0.35 * (float(last.get("H2_Compressor_Load", 0.0)) - 0.75))
        heuristic += max(0.0, 0.2 * (11.0 - float(last.get("H2_Header_Pressure", 11.0))))
        heuristic = float(np.clip(heuristic, 0.0, 1.0))
        conf = float(np.clip(0.6 - confidence_penalty, 0.05, 0.95))
        notes = ["Using heuristic fallback: trained H2 risk model artifact not found."]
        feats = [
            FeatureContribution(name="H2_Compressor_Load", value=float(last.get("H2_Compressor_Load", 0.0)), contribution=0.2),
            FeatureContribution(name="H2_Header_Pressure", value=float(last.get("H2_Header_Pressure", 0.0)), contribution=0.16),
            FeatureContribution(name="H2_Compressor_Limit_Flag", value=float(bool(last.get("H2_Compressor_Limit_Flag", False))), contribution=0.14),
        ]
        return ConstraintRiskResponse(
            forecast=H2RiskForecast(
                timestamp=pd.Timestamp.utcnow().to_pydatetime(),
                horizon_min=60,
                p_below_threshold=heuristic,
                q_pressure_low=p_quant,
                confidence=conf,
            ),
            explanation=H2RiskExplanation(top_features=feats, notes=notes),
            recommended_actions_stub=_action_stub(heuristic),
            recent_risk=[heuristic],
        )

    feats, _ = build_feature_frame(window_df)
    feats = feats.reindex(columns=artifact["feature_columns"], fill_value=0.0)
    x_cur = feats.tail(1)
    p_now = float(_predict_proba(artifact["model"], x_cur)[1])

    # risk sparkline for last 6h using the same model pipeline
    hist = feats.tail(360)
    if len(hist) > 0:
        ph = artifact["model"].predict_proba(hist)
        classes = getattr(artifact["model"], "classes_", np.array([0, 1]))
        if ph.shape[1] == 1:
            risk_hist = [float(ph[i, 0] if int(classes[0]) == 1 else 0.0) for i in range(len(hist))]
        else:
            idx = int(np.where(classes == 1)[0][0]) if np.any(classes == 1) else 1
            risk_hist = [float(ph[i, idx]) for i in range(len(hist))]
    else:
        risk_hist = []

    baseline = pd.Series(artifact["baseline_mean"])
    top = _local_contributions(artifact["model"], x_cur, baseline, artifact["feature_columns"])[:5]

    conf = float(np.clip(0.9 - confidence_penalty, 0.05, 0.99))
    notes = [
        "Risk model uses only the 8 key hydrogen balance tags plus derived lags/rolling stats.",
        f"Pressure threshold={artifact['p_threshold']:.2f}, horizon={artifact['horizon_minutes']} min.",
    ]

    return ConstraintRiskResponse(
        forecast=H2RiskForecast(
            timestamp=pd.Timestamp.utcnow().to_pydatetime(),
            horizon_min=int(artifact["horizon_minutes"]),
            p_below_threshold=p_now,
            q_pressure_low=p_quant,
            confidence=conf,
        ),
        explanation=H2RiskExplanation(top_features=top, notes=notes),
        recommended_actions_stub=_action_stub(p_now),
        recent_risk=risk_hist,
    )


def _action_stub(p: float) -> list[str]:
    if p > 0.7:
        return [
            "Reduce hydrocracker severity/feed to protect header pressure.",
            "Prioritize DHT hydrogen protection when sulfur is near spec.",
            "Avoid compressor over-limit by moderating total makeup flow.",
        ]
    if p > 0.4:
        return ["Monitor compressor load and pressure trend.", "Prepare a conservative feed/severity trim if risk rises."]
    return ["Maintain current operation; continue monitoring hydrogen balance."]
