from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from refinery_schemas.schemas import ConstraintEnvelope

from .constraints import bounds_from_envelope, hard_safety_ok, ramp_feasible
from .objective import ObjectiveWeights, expected_objective


@dataclass
class SolveOutput:
    feasible: bool
    x: dict[str, float] | None
    confidence: float
    active_constraints: list[str]
    reason: str | None = None


def _predict_next(cur: dict, x: list[float]) -> tuple[float, float, float]:
    s_cr, s_ht, F_cr, F_ht = x
    # lightweight one-step surrogate tied to simulator equations
    C_cr = 0.045 * F_cr * (1 + 0.6 * s_cr) / max(0.55, cur["a_cr"])
    C_ht = 0.038 * F_ht * (1 + 0.4 * s_ht) / max(0.55, cur["a_ht"])
    C = C_cr + C_ht
    P = min(13.0, 9.8 * (1 - 0.15 * cur["f_hx"]))
    L = 0.08 + 0.02 * C
    H_next = max(0.0, min(cur["H_max"], cur["H"] + (P - C - L)))

    s_in = cur.get("S_true", 12.0) * 1.2
    S_next = float(max(0.0, s_in * np.exp(-3.8 * s_ht * cur["a_ht"])))

    value = 52.0 * F_cr * (1 + 0.18 * s_cr * cur["a_cr"]) + 34.0 * F_ht
    energy = 16 + 2 * P + 8 * cur["f_hx"]
    profit = value - energy - 0.8 * C
    return H_next, S_next, profit


def solve_action(
    cur: dict,
    env: ConstraintEnvelope,
    uncertainty: float,
    weights: ObjectiveWeights,
) -> SolveOutput:
    x0 = [cur["s_cr"], cur["s_ht"], cur["F_cr"], cur["F_ht"]]
    base_bounds = bounds_from_envelope(env)
    # Encode ramp limits directly in decision bounds to keep optimizer feasible by construction.
    bounds = [
        (max(base_bounds[0][0], x0[0] - env.ramp_s), min(base_bounds[0][1], x0[0] + env.ramp_s)),
        (max(base_bounds[1][0], x0[1] - env.ramp_s), min(base_bounds[1][1], x0[1] + env.ramp_s)),
        (max(base_bounds[2][0], x0[2] - env.ramp_f), min(base_bounds[2][1], x0[2] + env.ramp_f)),
        (max(base_bounds[3][0], x0[3] - env.ramp_f), min(base_bounds[3][1], x0[3] + env.ramp_f)),
    ]

    def f(x: np.ndarray) -> float:
        H_next, S_next, profit = _predict_next(cur, x.tolist())
        h2_risk = max(0.0, env.H_safe - H_next)
        q_risk = max(0.0, S_next - cur["S_spec"])
        move = np.abs(x - np.array(x0)).sum()
        obj = expected_objective(profit, h2_risk, q_risk, 0.0, move, weights)
        return -obj

    res = minimize(f, x0=np.array(x0), method="SLSQP", bounds=bounds)
    if not res.success:
        return SolveOutput(feasible=False, x=None, confidence=0.0, active_constraints=[], reason="optimizer failed")

    x = res.x.tolist()
    if not ramp_feasible(x, cur, env):
        return SolveOutput(feasible=False, x=None, confidence=0.0, active_constraints=["ramp"], reason="ramp infeasible")

    pred_H, pred_S, _ = _predict_next(cur, x)
    if not hard_safety_ok(pred_H, pred_S, cur["S_spec"], uncertainty, env):
        return SolveOutput(
            feasible=False,
            x=None,
            confidence=0.0,
            active_constraints=["H_safe_or_S_margin"],
            reason="no safe recommendation",
        )

    confidence = float(max(0.0, min(1.0, 1.0 - uncertainty)))
    active = []
    if abs(pred_H - env.H_safe) < 5.0:
        active.append("H_safe")
    sulfur_limit = cur["S_spec"] - (env.S_margin_base + env.S_uncertainty_k * uncertainty)
    if abs(pred_S - sulfur_limit) < 1.0:
        active.append("S_margin")

    return SolveOutput(
        feasible=True,
        x={"s_cr": x[0], "s_ht": x[1], "F_cr": x[2], "F_ht": x[3]},
        confidence=confidence,
        active_constraints=active,
    )
