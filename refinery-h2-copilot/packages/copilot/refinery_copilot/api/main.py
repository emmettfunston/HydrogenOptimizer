from __future__ import annotations

import os
from pathlib import Path
from datetime import datetime, timezone

import httpx
from fastapi import FastAPI, Query
import yaml
from refinery_schemas.constants import H2_KEY_TAGS
from refinery_schemas.schemas import ConstraintEnvelope, ConstraintRiskResponse, Recommendation

from refinery_copilot.datasource.opcua import OPCUADataSource
from refinery_copilot.explain.why import explain_drivers
from refinery_copilot.features.align import align_to_minute
from refinery_copilot.features.modes import segment_mode
from refinery_copilot.models.drift import drift_score
from refinery_copilot.models.h2_constraint_risk import infer_h2_constraint_risk, load_h2_risk_model
from refinery_copilot.models.h2_forecast import forecast_h2
from refinery_copilot.models.model_loader import load_model_bundle
from refinery_copilot.models.quality_softsensor import forecast_quality
from refinery_copilot.optimize.objective import ObjectiveWeights
from refinery_copilot.optimize.solver import solve_action

SIMULATOR_API_URL = os.getenv("SIMULATOR_API_URL", "http://simulator:8001")
SIMULATOR_OPCUA_URL = os.getenv("SIMULATOR_OPCUA_URL", "opc.tcp://simulator:4840/refinery/opcua")
MODEL_ARTIFACT_DIR = os.getenv("MODEL_ARTIFACT_DIR", "/app/artifacts")
COPILOT_CONFIG_PATH = os.getenv("COPILOT_CONFIG_PATH", "packages/copilot/refinery_copilot/config.yaml")

datasource = OPCUADataSource(opcua_url=SIMULATOR_OPCUA_URL, simulator_api_url=SIMULATOR_API_URL)
constraint_env = ConstraintEnvelope()
weights = ObjectiveWeights()
model_bundle = load_model_bundle(MODEL_ARTIFACT_DIR)
h2_risk_cfg: dict = {}
h2_risk_model: dict | None = None

app = FastAPI(title="Refinery Copilot API", version="0.1.0")


def _get_model_bundle() -> dict | None:
    global model_bundle
    if model_bundle is None:
        model_bundle = load_model_bundle(MODEL_ARTIFACT_DIR)
    return model_bundle


def _load_h2_risk_cfg() -> dict:
    global h2_risk_cfg
    if h2_risk_cfg:
        return h2_risk_cfg
    p = Path(COPILOT_CONFIG_PATH)
    if p.exists():
        h2_risk_cfg = yaml.safe_load(p.read_text(encoding="utf-8")).get("h2_risk", {})
    else:
        h2_risk_cfg = {}
    h2_risk_cfg.setdefault("p_threshold", 11.0)
    h2_risk_cfg.setdefault("horizon_minutes", 60)
    h2_risk_cfg.setdefault("feature_window_minutes", 120)
    h2_risk_cfg.setdefault("model_path", "models/h2_constraint_risk.joblib")
    return h2_risk_cfg


def _resolve_model_path() -> str:
    cfg = _load_h2_risk_cfg()
    from_env = os.getenv("H2_RISK_MODEL_PATH")
    if from_env:
        return from_env
    model_path = str(cfg.get("model_path", "models/h2_constraint_risk.joblib"))
    return model_path


def _get_h2_risk_model() -> dict | None:
    global h2_risk_model
    if h2_risk_model is None:
        h2_risk_model = load_h2_risk_model(_resolve_model_path())
    return h2_risk_model


@app.get("/health")
async def health() -> dict:
    return {
        "ok": True,
        "trained_models_loaded": _get_model_bundle() is not None,
        "h2_risk_model_loaded": _get_h2_risk_model() is not None,
    }


@app.get("/state/current")
async def state_current() -> dict:
    cur = await datasource.get_current()
    cur["advisory_only"] = True
    return cur


@app.get("/forecast/h2")
async def h2_forecast(hours: int = 6) -> dict:
    df = align_to_minute(await datasource.get_window(minutes=max(60, hours * 60)))
    forecast = forecast_h2(df, horizon_minutes=hours * 60, model_bundle=_get_model_bundle())
    return forecast.model_dump(mode="json")


@app.get("/forecast/quality")
async def quality_forecast(hours: int = 4) -> dict:
    df = align_to_minute(await datasource.get_window(minutes=max(120, hours * 60)))
    forecast = forecast_quality(df, horizon_minutes=hours * 60, model_bundle=_get_model_bundle())
    return forecast.model_dump(mode="json")


@app.get("/forecast/h2_risk")
async def h2_constraint_risk() -> ConstraintRiskResponse:
    cfg = _load_h2_risk_cfg()
    window_minutes = int(cfg.get("feature_window_minutes", 120))
    df = align_to_minute(await datasource.get_window(minutes=max(120, window_minutes)))
    drift = drift_score(df) if not df.empty else 0.6
    missing_penalty = 0.0
    if not df.empty:
        missing_penalty = float(df[[c for c in H2_KEY_TAGS if c in df.columns]].isna().mean().mean()) if all(
            c in df.columns for c in H2_KEY_TAGS
        ) else 0.35
    resp = infer_h2_constraint_risk(
        window_df=df.tail(window_minutes),
        artifact=_get_h2_risk_model(),
        confidence_penalty=min(0.8, 0.5 * drift + 0.7 * missing_penalty),
    )
    return resp


@app.get("/recommendation")
async def recommendation() -> dict:
    cur = await datasource.get_current()
    if "H" not in cur or "s_cr" not in cur:
        return Recommendation(
            ts=datetime.now(tz=timezone.utc),
            feasible=False,
            confidence=0.0,
            uncertainty=1.0,
            refusal_reason="insufficient tag data",
        ).model_dump(mode="json")

    df = align_to_minute(await datasource.get_window(minutes=24 * 60))
    bundle = _get_model_bundle()
    h2_fc = forecast_h2(df, horizon_minutes=180, model_bundle=bundle)
    q_fc = forecast_quality(df, horizon_minutes=120, model_bundle=bundle)
    h2_risk = infer_h2_constraint_risk(df.tail(int(_load_h2_risk_cfg().get("feature_window_minutes", 120))), _get_h2_risk_model())
    drift = drift_score(df)
    uncertainty = min(
        1.0,
        0.35 * h2_fc.uncertainty_score
        + 0.35 * q_fc.uncertainty_score
        + 0.45 * drift
        + 0.25 * h2_risk.forecast.p_below_threshold,
    )

    if uncertainty > 0.85:
        rec = Recommendation(
            ts=datetime.now(tz=timezone.utc),
            feasible=False,
            confidence=0.0,
            uncertainty=uncertainty,
            refusal_reason="epistemic uncertainty too high",
            why=["Uncertainty and/or drift exceeds advisory threshold."],
        )
        return rec.model_dump(mode="json")

    out = solve_action(cur, constraint_env, uncertainty, weights)
    if not out.feasible or not out.x:
        rec = Recommendation(
            ts=datetime.now(tz=timezone.utc),
            feasible=False,
            confidence=0.0,
            uncertainty=uncertainty,
            active_constraints=out.active_constraints,
            refusal_reason=out.reason or "no safe recommendation",
            why=explain_drivers(cur, h2_fc.risk_probability, q_fc.risk_probability, drift),
        )
        await _publish_recommendation(rec.model_dump(mode="json"))
        return rec.model_dump(mode="json")

    delta = {k: out.x[k] - float(cur[k]) for k in out.x}
    exp_delta = float((cur["F_cr"] * 52 + cur["F_ht"] * 34) * 0.01 - uncertainty * 100)

    rec = Recommendation(
        ts=datetime.now(tz=timezone.utc),
        feasible=True,
        action=out.x,
        delta=delta,
        expected_delta_profit=exp_delta,
        confidence=out.confidence,
        uncertainty=uncertainty,
        active_constraints=out.active_constraints,
        why=explain_drivers(cur, h2_fc.risk_probability, q_fc.risk_probability, drift),
    )
    payload = rec.model_dump(mode="json")
    payload["mode"] = segment_mode(df)
    await _publish_recommendation(payload)
    return payload


@app.get("/whatif")
async def whatif(
    s_cr: float = Query(...),
    s_ht: float = Query(...),
    F_cr: float = Query(...),
    F_ht: float = Query(...),
) -> dict:
    cur = await datasource.get_current()
    action = {"s_cr": s_cr, "s_ht": s_ht, "F_cr": F_cr, "F_ht": F_ht}
    # Surrogate next-step deltas
    c_now = 0.045 * cur["F_cr"] * (1 + 0.6 * cur["s_cr"]) / max(0.55, cur["a_cr"]) + 0.038 * cur["F_ht"] * (
        1 + 0.4 * cur["s_ht"]
    ) / max(0.55, cur["a_ht"])
    c_new = 0.045 * F_cr * (1 + 0.6 * s_cr) / max(0.55, cur["a_cr"]) + 0.038 * F_ht * (1 + 0.4 * s_ht) / max(0.55, cur["a_ht"])
    dC = c_new - c_now
    dH = -dC
    s_now = cur["S_true"]
    s_new = max(0.0, s_now * (cur["s_ht"] / max(0.01, s_ht)) * 0.98)

    return {
        "advisory_only": True,
        "delta_C_total": dC,
        "delta_H_next": dH,
        "S_pred_next": s_new,
        "offspec_risk": float(s_new > cur["S_spec"]),
        "input_action": action,
    }


@app.post("/config")
async def update_config(new_env: ConstraintEnvelope) -> dict:
    global constraint_env
    constraint_env = new_env
    return {"status": "updated", "constraint_envelope": constraint_env.model_dump()}


@app.get("/evaluate/baseline-vs-ai")
async def evaluate_baseline_vs_ai(duration_minutes: int = 720, seed: int = 42) -> dict:
    async with httpx.AsyncClient(timeout=60) as client:
        baseline = (await client.get(
            f"{SIMULATOR_API_URL}/sim/evaluate/baseline",
            params={"duration_minutes": duration_minutes, "seed": seed},
        )).json()

        # AI-applied-in-simulation only (still advisory product behavior).
        await client.post(f"{SIMULATOR_API_URL}/sim/reset", json={"seed": seed})
        for _ in range(duration_minutes):
            rec = (await recommendation())
            if rec.get("feasible") and rec.get("action"):
                await client.post(
                    f"{SIMULATOR_API_URL}/sim/step",
                    json={"controller": "manual", "action": rec["action"]},
                )
            else:
                await client.post(f"{SIMULATOR_API_URL}/sim/step", json={"controller": "baseline"})

        hist = (await client.get(f"{SIMULATOR_API_URL}/state/history", params={"minutes": duration_minutes})).json()

    total_profit = float(sum(x["Pi"] for x in hist))
    scarcity = int(sum(1 for x in hist if x["H2_scarcity"]))
    offspec = int(sum(1 for x in hist if x["offspec"]))
    giveaway = float(sum(max(0.0, x["S_spec"] - x["S_true"]) for x in hist))
    energy_total = float(sum(x["E"] for x in hist))
    constraint_hits = int(sum(1 for x in hist if x["constraint_hit"]))

    ai_result = {
        "metadata": {
            "seed": seed,
            "duration_minutes": duration_minutes,
            "speed": 1.0,
            "policy": "copilot_advisory_sim_apply_only",
            "applied_advisory": True,
            "params": {},
        },
        "total_profit": total_profit,
        "scarcity_minutes": scarcity,
        "offspec_minutes": offspec,
        "giveaway": giveaway,
        "energy_total": energy_total,
        "constraint_hits": constraint_hits,
    }

    return {
        "advisory_only": True,
        "note": "AI actions are applied only inside simulator for evaluation.",
        "baseline": baseline,
        "ai_applied_in_sim": ai_result,
    }


async def _publish_recommendation(payload: dict) -> None:
    async with httpx.AsyncClient(timeout=10) as client:
        mapped = {
            "s_cr": payload.get("action", {}).get("s_cr", ""),
            "s_ht": payload.get("action", {}).get("s_ht", ""),
            "F_cr": payload.get("action", {}).get("F_cr", ""),
            "F_ht": payload.get("action", {}).get("F_ht", ""),
            "confidence": payload.get("confidence", ""),
            "refusal_reason": payload.get("refusal_reason", ""),
            "ts": payload.get("ts", ""),
        }
        try:
            await client.post(f"{SIMULATOR_API_URL}/recommendations", json={"values": mapped})
        except Exception:
            pass
