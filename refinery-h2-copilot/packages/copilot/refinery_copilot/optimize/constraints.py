from __future__ import annotations

from refinery_schemas.schemas import ConstraintEnvelope


def bounds_from_envelope(env: ConstraintEnvelope) -> list[tuple[float, float]]:
    return [
        (env.s_cr_min, env.s_cr_max),
        (env.s_ht_min, env.s_ht_max),
        (env.F_cr_min, env.F_cr_max),
        (env.F_ht_min, env.F_ht_max),
    ]


def ramp_feasible(x: list[float], cur: dict, env: ConstraintEnvelope) -> bool:
    return (
        abs(x[0] - cur["s_cr"]) <= env.ramp_s
        and abs(x[1] - cur["s_ht"]) <= env.ramp_s
        and abs(x[2] - cur["F_cr"]) <= env.ramp_f
        and abs(x[3] - cur["F_ht"]) <= env.ramp_f
    )


def hard_safety_ok(
    pred_H_next: float,
    pred_S_next: float,
    s_spec: float,
    uncertainty: float,
    env: ConstraintEnvelope,
) -> bool:
    sulfur_limit = s_spec - (env.S_margin_base + env.S_uncertainty_k * uncertainty)
    return pred_H_next >= env.H_safe and pred_S_next <= sulfur_limit
