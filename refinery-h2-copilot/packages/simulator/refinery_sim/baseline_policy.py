from __future__ import annotations

from .params import SimParams
from .state import SimAction, SimState


def conservative_policy(state: SimState, p: SimParams) -> SimAction:
    s_cr, s_ht = state.s_cr, state.s_ht
    F_cr, F_ht = state.F_cr, state.F_ht

    if state.H < p.H_min + 25:
        s_cr -= p.ramp_s
        F_cr -= p.ramp_f
        s_ht -= 0.5 * p.ramp_s
    else:
        if state.H > p.H_min + 65:
            s_cr += 0.5 * p.ramp_s
            F_cr += 0.5 * p.ramp_f

    # quality buffer: baseline overcleans to avoid offspec
    s_ht += 0.25 * p.ramp_s

    s_cr = max(0.0, min(1.0, s_cr))
    s_ht = max(0.0, min(1.0, s_ht))
    F_cr = max(0.0, min(p.F_cr_max, F_cr))
    F_ht = max(0.0, min(p.F_ht_max, F_ht))

    return SimAction(s_cr=s_cr, s_ht=s_ht, F_cr=F_cr, F_ht=F_ht)
