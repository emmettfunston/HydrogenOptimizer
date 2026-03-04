import numpy as np

from refinery_sim.dynamics import step
from refinery_sim.params import SimParams
from refinery_sim.state import SimAction, SimState


def test_dynamics_bounds_and_no_nans() -> None:
    p = SimParams()
    rng = np.random.default_rng(7)
    s = SimState(H=p.H_init, a_cr=p.a_cr_init, a_ht=p.a_ht_init, f_hx=p.f_hx_init, S_in=p.S_in_init)
    action = SimAction(s_cr=0.5, s_ht=0.6, F_cr=80.0, F_ht=70.0)

    for _ in range(2000):
        s, out = step(s, action, p, rng)
        assert np.isfinite(s.H)
        assert 0.0 <= s.H <= p.H_max
        assert p.a_min <= s.a_cr <= 1.0
        assert p.a_min <= s.a_ht <= 1.0
        assert 0.0 <= s.f_hx <= 1.0
        assert np.isfinite(out["Pi"])
