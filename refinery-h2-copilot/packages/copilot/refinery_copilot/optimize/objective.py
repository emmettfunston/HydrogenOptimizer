from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ObjectiveWeights:
    w_profit: float = 1.0
    w_h2_risk: float = 220.0
    w_quality_risk: float = 250.0
    w_energy: float = 1.0
    w_move: float = 12.0


def expected_objective(
    expected_profit: float,
    h2_risk: float,
    quality_risk: float,
    energy: float,
    move_penalty: float,
    w: ObjectiveWeights,
) -> float:
    return (
        w.w_profit * expected_profit
        - w.w_h2_risk * h2_risk
        - w.w_quality_risk * quality_risk
        - w.w_energy * energy
        - w.w_move * move_penalty
    )
