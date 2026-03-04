from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from refinery_schemas.schemas import TagSnapshot


@dataclass
class SimAction:
    s_cr: float
    s_ht: float
    F_cr: float
    F_ht: float


@dataclass
class SimState:
    minute: int = 0
    H: float = 460.0
    a_cr: float = 0.98
    a_ht: float = 0.99
    f_hx: float = 0.08
    psa_recovery: float = 0.9
    S_in: float = 23.0
    s_cr: float = 0.5
    s_ht: float = 0.65
    F_cr: float = 80.0
    F_ht: float = 75.0
    ts: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))


def to_snapshot(state: SimState, outputs: dict) -> TagSnapshot:
    return TagSnapshot(
        ts=state.ts,
        minute=state.minute,
        H=outputs["H"],
        P=outputs["P"],
        C_total=outputs["C_total"],
        C_cr=outputs["C_cr"],
        C_ht=outputs["C_ht"],
        H_min=outputs["H_min"],
        H_max=outputs["H_max"],
        a_cr=state.a_cr,
        a_ht=state.a_ht,
        f_hx=state.f_hx,
        PSA_Recovery=state.psa_recovery,
        s_cr=state.s_cr,
        s_ht=state.s_ht,
        F_cr=state.F_cr,
        F_ht=state.F_ht,
        S_true=outputs["S_true"],
        S_lab=outputs["S_lab"],
        S_spec=outputs["S_spec"],
        Pi=outputs["Pi"],
        E=outputs["E"],
        pen_H2=outputs["pen_H2"],
        pen_spec=outputs["pen_spec"],
        pen_give=outputs["pen_give"],
        H2_Header_Pressure=outputs["H2_Header_Pressure"],
        H2_Production_Flow=outputs["H2_Production_Flow"],
        H2_Purity=outputs["H2_Purity"],
        H2_Compressor_Load=outputs["H2_Compressor_Load"],
        H2_Compressor_Limit_Flag=outputs["H2_Compressor_Limit_Flag"],
        HC_Makeup_H2_Flow=outputs["HC_Makeup_H2_Flow"],
        DHT_Makeup_H2_Flow=outputs["DHT_Makeup_H2_Flow"],
        H2_Purge_Flow=outputs["H2_Purge_Flow"],
        H2_scarcity=outputs["H2_scarcity"],
        offspec=outputs["offspec"],
        constraint_hit=outputs["constraint_hit"],
    )
