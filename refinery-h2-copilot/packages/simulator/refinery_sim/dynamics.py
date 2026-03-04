from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from .params import SimParams
from .state import SimAction, SimState


def _clip(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))


def apply_action_limits(prev: SimState, action: SimAction, p: SimParams) -> SimAction:
    s_cr = _clip(action.s_cr, max(0.0, prev.s_cr - p.ramp_s), min(1.0, prev.s_cr + p.ramp_s))
    s_ht = _clip(action.s_ht, max(0.0, prev.s_ht - p.ramp_s), min(1.0, prev.s_ht + p.ramp_s))
    F_cr = _clip(
        action.F_cr,
        max(0.0, prev.F_cr - p.ramp_f),
        min(p.F_cr_max, prev.F_cr + p.ramp_f),
    )
    F_ht = _clip(
        action.F_ht,
        max(0.0, prev.F_ht - p.ramp_f),
        min(p.F_ht_max, prev.F_ht + p.ramp_f),
    )
    return SimAction(s_cr=s_cr, s_ht=s_ht, F_cr=F_cr, F_ht=F_ht)


def step(state: SimState, action: SimAction, p: SimParams, rng: np.random.Generator) -> tuple[SimState, dict]:
    dt = p.dt_min
    action = apply_action_limits(state, action, p)

    eps_prod_t = float(rng.normal(0.0, p.eps_prod_sigma))
    xi_t = float(rng.normal(0.0, p.xi_sigma))
    noise_small = float(rng.normal(0.0, p.noise_small_sigma))

    P_raw_t = p.P0 * (1.0 + eps_prod_t) * (1.0 - 0.15 * state.f_hx)
    P_t = min(P_raw_t, p.P_max)

    C_cr_t = p.k_cr * action.F_cr * (1.0 + p.alpha_cr * action.s_cr) * (1.0 / state.a_cr)
    C_ht_t = p.k_ht * action.F_ht * (1.0 + p.alpha_ht * action.s_ht) * (1.0 / state.a_ht)
    C_t = C_cr_t + C_ht_t

    L_t = p.l0 + p.l1 * C_t

    H_next = _clip(state.H + dt * (P_t - C_t - L_t), 0.0, p.H_max)

    a_cr_next = _clip(state.a_cr - p.d_cr * dt + noise_small, p.a_min, 1.0)
    a_ht_next = _clip(state.a_ht - p.d_ht * dt + noise_small, p.a_min, 1.0)
    f_hx_next = _clip(state.f_hx + p.d_hx * dt + noise_small, 0.0, 1.0)
    psa_recovery_next = _clip(
        state.psa_recovery - p.d_psa * dt - 0.0015 * max(0.0, L_t - p.l0) + 0.0005 * noise_small,
        p.psa_recovery_min,
        0.99,
    )

    S_in_next = _clip(
        state.S_in + float(rng.normal(0.0, p.S_in_rw_sigma)),
        p.S_in_min,
        p.S_in_max,
    )

    S_true_t = state.S_in * np.exp(-p.beta * action.s_ht * state.a_ht) * (1.0 + 0.2 * xi_t)
    S_true_t = float(max(0.0, S_true_t))

    V_cr_t = p.m_cr * action.F_cr * (1.0 + p.gamma_cr * action.s_cr * state.a_cr)
    V_ht_t = p.m_ht * action.F_ht
    E_t = p.c_fuel * (p.e0 + p.e1 * P_t + p.e2 * state.f_hx)

    pen_H2_t = p.lambda_H2 * (p.H_min - state.H) ** 2 if state.H < p.H_min else 0.0
    pen_spec_t = p.lambda_spec * (S_true_t - p.S_spec) ** 2 if S_true_t > p.S_spec else 0.0
    pen_give_t = p.lambda_give * max(0.0, p.S_spec - S_true_t)

    Pi_t = V_cr_t + V_ht_t - E_t - p.c_H2 * C_t - pen_H2_t - pen_spec_t - pen_give_t

    S_lab_t = None
    if state.minute > p.D_lab_min and state.minute % p.T_lab_min == 0:
        S_lab_t = max(0.0, S_true_t + float(rng.normal(0.0, p.sigma_lab)))

    h2_purge_flow = max(0.0, L_t + 0.02 * max(0.0, p.H_min - H_next) + float(rng.normal(0.0, 0.01)))
    h2_purity = _clip(
        p.purity_base - p.purity_fouling_k * state.f_hx + p.purity_recovery_k * (state.psa_recovery - p.psa_recovery_min),
        0.7,
        0.999,
    )
    h2_purity = _clip(h2_purity + float(rng.normal(0.0, p.purity_sigma)), 0.7, 0.999)

    h2_compressor_load = _clip(
        0.25 + 0.5 * (P_t / p.P_max) + 0.45 * ((C_t + h2_purge_flow) / p.compressor_flow_capacity) + float(rng.normal(0.0, 0.01)),
        0.0,
        1.0,
    )
    h2_compressor_limit_flag = bool(h2_compressor_load > 0.95 or (C_t + h2_purge_flow) > p.compressor_flow_capacity)

    h2_header_pressure = (
        p.pressure_base
        + p.pressure_k_inventory * (H_next / max(1e-6, p.H_max))
        - p.pressure_k_demand * C_t
        + float(rng.normal(0.0, p.pressure_sigma))
    )
    h2_header_pressure = _clip(h2_header_pressure, p.pressure_min, p.pressure_max)

    constraint_hit = H_next <= 0.0 or H_next >= p.H_max

    new_state = SimState(
        minute=state.minute + 1,
        H=H_next,
        a_cr=a_cr_next,
        a_ht=a_ht_next,
        f_hx=f_hx_next,
        psa_recovery=psa_recovery_next,
        S_in=S_in_next,
        s_cr=action.s_cr,
        s_ht=action.s_ht,
        F_cr=action.F_cr,
        F_ht=action.F_ht,
        ts=state.ts + timedelta(minutes=1) if state.minute > 0 else datetime.now(tz=timezone.utc),
    )

    outputs = {
        "H": H_next,
        "P": float(P_t),
        "C_total": float(C_t),
        "C_cr": float(C_cr_t),
        "C_ht": float(C_ht_t),
        "H_min": p.H_min,
        "H_max": p.H_max,
        "S_true": S_true_t,
        "S_lab": S_lab_t,
        "S_spec": p.S_spec,
        "Pi": float(Pi_t),
        "E": float(E_t),
        "pen_H2": float(pen_H2_t),
        "pen_spec": float(pen_spec_t),
        "pen_give": float(pen_give_t),
        "H2_Header_Pressure": float(h2_header_pressure),
        "H2_Production_Flow": float(P_t),
        "H2_Purity": float(h2_purity),
        "PSA_Recovery": float(psa_recovery_next),
        "H2_Compressor_Load": float(h2_compressor_load),
        "H2_Compressor_Limit_Flag": h2_compressor_limit_flag,
        "HC_Makeup_H2_Flow": float(C_cr_t),
        "DHT_Makeup_H2_Flow": float(C_ht_t),
        "H2_Purge_Flow": float(h2_purge_flow),
        "H2_scarcity": H_next < p.H_min,
        "offspec": S_true_t > p.S_spec,
        "constraint_hit": constraint_hit,
    }
    return new_state, outputs
