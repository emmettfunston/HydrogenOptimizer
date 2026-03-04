from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from refinery_schemas.schemas import EpisodeMetadata, EpisodeResult

from .baseline_policy import conservative_policy
from .dynamics import step
from .logging import write_episode_logs
from .params import SimParams
from .state import SimAction, SimState, to_snapshot

Policy = Callable[[SimState, SimParams], SimAction]


class SimulationEnvironment:
    def __init__(self, params: SimParams | None = None, seed: int = 42, log_dir: str = "/tmp/refinery"):
        self.params = params or SimParams()
        self.log_dir = Path(log_dir)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.state = SimState(
            H=self.params.H_init,
            a_cr=self.params.a_cr_init,
            a_ht=self.params.a_ht_init,
            f_hx=self.params.f_hx_init,
            psa_recovery=self.params.psa_recovery_init,
            S_in=self.params.S_in_init,
        )
        self.history: list[dict] = []
        self.last_outputs: dict = {
            "H": self.state.H,
            "P": 0.0,
            "C_total": 0.0,
            "C_cr": 0.0,
            "C_ht": 0.0,
            "H_min": self.params.H_min,
            "H_max": self.params.H_max,
            "S_true": self.params.S_in_init,
            "S_lab": None,
            "S_spec": self.params.S_spec,
            "Pi": 0.0,
            "E": 0.0,
            "pen_H2": 0.0,
            "pen_spec": 0.0,
            "pen_give": 0.0,
            "H2_Header_Pressure": self.params.pressure_base,
            "H2_Production_Flow": 0.0,
            "H2_Purity": self.params.purity_base,
            "PSA_Recovery": self.params.psa_recovery_init,
            "H2_Compressor_Load": 0.0,
            "H2_Compressor_Limit_Flag": False,
            "HC_Makeup_H2_Flow": 0.0,
            "DHT_Makeup_H2_Flow": 0.0,
            "H2_Purge_Flow": 0.0,
            "H2_scarcity": False,
            "offspec": False,
            "constraint_hit": False,
        }

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.state = SimState(
            H=self.params.H_init,
            a_cr=self.params.a_cr_init,
            a_ht=self.params.a_ht_init,
            f_hx=self.params.f_hx_init,
            psa_recovery=self.params.psa_recovery_init,
            S_in=self.params.S_in_init,
        )
        self.history = []

    def step(self, action: SimAction) -> dict:
        self.state, outputs = step(self.state, action, self.params, self.rng)
        snapshot = to_snapshot(self.state, outputs)
        record = snapshot.model_dump()
        self.history.append(record)
        self.last_outputs = outputs
        return record

    def run_episode(
        self,
        duration_minutes: int,
        policy: Policy | None = None,
        apply_advisory: bool = False,
    ) -> EpisodeResult:
        policy = policy or conservative_policy
        self.reset(self.seed)
        for _ in range(duration_minutes):
            action = policy(self.state, self.params)
            self.step(action)

        result = self._summarize_result(
            duration_minutes=duration_minutes,
            policy_name="baseline" if policy == conservative_policy else "custom",
            applied_advisory=apply_advisory,
        )
        metadata = result.metadata
        write_episode_logs(self.history, metadata, self.log_dir)
        return result

    def _summarize_result(
        self,
        duration_minutes: int,
        policy_name: str,
        applied_advisory: bool,
    ) -> EpisodeResult:
        total_profit = float(sum(x["Pi"] for x in self.history))
        scarcity_minutes = int(sum(1 for x in self.history if x["H2_scarcity"]))
        offspec_minutes = int(sum(1 for x in self.history if x["offspec"]))
        giveaway = float(sum(max(0.0, x["S_spec"] - x["S_true"]) for x in self.history))
        energy_total = float(sum(x["E"] for x in self.history))
        constraint_hits = int(sum(1 for x in self.history if x["constraint_hit"]))

        metadata = EpisodeMetadata(
            seed=self.seed,
            duration_minutes=duration_minutes,
            speed=1.0,
            policy=policy_name,
            applied_advisory=applied_advisory,
            params=self.params.to_dict(),
        )

        return EpisodeResult(
            metadata=metadata,
            total_profit=total_profit,
            scarcity_minutes=scarcity_minutes,
            offspec_minutes=offspec_minutes,
            giveaway=giveaway,
            energy_total=energy_total,
            constraint_hits=constraint_hits,
        )
