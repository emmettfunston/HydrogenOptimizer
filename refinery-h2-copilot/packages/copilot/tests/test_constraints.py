from refinery_schemas.schemas import ConstraintEnvelope

from refinery_copilot.optimize.objective import ObjectiveWeights
from refinery_copilot.optimize.solver import solve_action


def test_solver_respects_bounds() -> None:
    env = ConstraintEnvelope()
    cur = {
        "H": 500,
        "H_max": 650,
        "H_min": 350,
        "S_spec": 10,
        "s_cr": 0.5,
        "s_ht": 0.6,
        "F_cr": 80,
        "F_ht": 70,
        "a_cr": 0.95,
        "a_ht": 0.96,
        "f_hx": 0.08,
        "S_true": 8,
    }
    out = solve_action(cur, env, uncertainty=0.1, weights=ObjectiveWeights())
    assert out.feasible
    assert out.x is not None
    assert env.s_cr_min <= out.x["s_cr"] <= env.s_cr_max
    assert env.s_ht_min <= out.x["s_ht"] <= env.s_ht_max


def test_solver_refuses_when_uncertainty_envelope_tight() -> None:
    env = ConstraintEnvelope(H_safe=640)
    cur = {
        "H": 420,
        "H_max": 650,
        "H_min": 350,
        "S_spec": 10,
        "s_cr": 0.5,
        "s_ht": 0.6,
        "F_cr": 80,
        "F_ht": 70,
        "a_cr": 0.95,
        "a_ht": 0.96,
        "f_hx": 0.08,
        "S_true": 8,
    }
    out = solve_action(cur, env, uncertainty=0.9, weights=ObjectiveWeights())
    assert not out.feasible
