from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from refinery_sim.baseline_policy import conservative_policy
from refinery_sim.env import SimulationEnvironment
from refinery_sim.params import SimParams
from refinery_sim.state import SimAction


def _load_config(config_path: str | Path) -> dict:
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))


def _randomized_params(base: SimParams, rng: np.random.Generator, cfg: dict) -> SimParams:
    r = cfg["randomization"]
    return replace(
        base,
        S_in_init=float(rng.uniform(r["sulfur_in_min"], r["sulfur_in_max"])),
        d_cr=float(base.d_cr * rng.uniform(r["catalyst_decay_mult_min"], r["catalyst_decay_mult_max"])),
        d_ht=float(base.d_ht * rng.uniform(r["catalyst_decay_mult_min"], r["catalyst_decay_mult_max"])),
        d_hx=float(base.d_hx * rng.uniform(r["fouling_mult_min"], r["fouling_mult_max"])),
        eps_prod_sigma=float(rng.uniform(r["production_noise_sigma_min"], r["production_noise_sigma_max"])),
    )


def _exploratory_policy(state, p: SimParams, rng: np.random.Generator, cfg: dict) -> SimAction:
    r = cfg["randomization"]
    base_action = conservative_policy(state, p)

    if rng.random() < 0.35:
        target_F_cr = float(rng.uniform(r["feed_cracker_min"], r["feed_cracker_max"]))
        target_F_ht = float(rng.uniform(r["feed_treater_min"], r["feed_treater_max"]))
    else:
        target_F_cr = base_action.F_cr
        target_F_ht = base_action.F_ht

    return SimAction(
        s_cr=float(np.clip(base_action.s_cr + rng.normal(0.0, p.ramp_s * 0.45), 0.0, 1.0)),
        s_ht=float(np.clip(base_action.s_ht + rng.normal(0.0, p.ramp_s * 0.45), 0.0, 1.0)),
        F_cr=float(np.clip(target_F_cr + rng.normal(0.0, p.ramp_f * 0.7), 0.0, p.F_cr_max)),
        F_ht=float(np.clip(target_F_ht + rng.normal(0.0, p.ramp_f * 0.7), 0.0, p.F_ht_max)),
    )


def _to_training_frame(df: pd.DataFrame, episode_id: int) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "episode_id": episode_id,
            "timestamp": pd.to_datetime(df["ts"], utc=True),
            "minute": df["minute"],
            "H_inventory": df["H"],
            "H_min": df["H_min"],
            "H2_production": df["P"],
            "H2_consumption_cracker": df["C_cr"],
            "H2_consumption_treater": df["C_ht"],
            "severity_cracker": df["s_cr"],
            "severity_treater": df["s_ht"],
            "feed_cracker": df["F_cr"],
            "feed_treater": df["F_ht"],
            "catalyst_activity_cracker": df["a_cr"],
            "catalyst_activity_treater": df["a_ht"],
            "fouling_factor": df["f_hx"],
            "quality_true": df["S_true"],
            "quality_lab": df["S_lab"],
            "profit": df["Pi"],
            "energy_cost": df["E"],
            "constraint_flags": (
                "scarcity="
                + df["H2_scarcity"].astype(str)
                + "|offspec="
                + df["offspec"].astype(str)
                + "|hit="
                + df["constraint_hit"].astype(str)
            ),
            "H2_scarcity": df["H2_scarcity"],
            "quality_violation": df["offspec"],
            "constraint_hit": df["constraint_hit"],
        }
    )
    return out


def generate_dataset(
    config_path: str | Path = "packages/training/config.yaml",
    n_episodes: int | None = None,
    episode_minutes: int | None = None,
) -> Path:
    cfg = _load_config(config_path)
    n_episodes = n_episodes or int(cfg["training"]["n_episodes"])
    episode_minutes = episode_minutes or int(cfg["training"]["episode_minutes"])

    out_path = Path(cfg["data"]["output_parquet"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seed = int(cfg["training"]["random_seed"])
    rng = np.random.default_rng(seed)

    frames: list[pd.DataFrame] = []
    for ep in range(n_episodes):
        params = _randomized_params(SimParams(), rng, cfg)
        env = SimulationEnvironment(params=params, seed=int(rng.integers(1, 1_000_000)), log_dir="/tmp/refinery_training")

        # randomized initial operating point for feed/severity diversity
        env.state.F_cr = float(rng.uniform(cfg["randomization"]["feed_cracker_min"], cfg["randomization"]["feed_cracker_max"]))
        env.state.F_ht = float(rng.uniform(cfg["randomization"]["feed_treater_min"], cfg["randomization"]["feed_treater_max"]))
        env.state.s_cr = float(rng.uniform(0.35, 0.75))
        env.state.s_ht = float(rng.uniform(0.45, 0.85))

        for _ in range(episode_minutes):
            action = _exploratory_policy(env.state, env.params, rng, cfg)
            env.step(action)

        frames.append(_to_training_frame(pd.DataFrame(env.history), episode_id=ep))

    dataset = pd.concat(frames, ignore_index=True)
    dataset.to_parquet(out_path, index=False)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic refinery training dataset")
    parser.add_argument("--config", default="packages/training/config.yaml")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--minutes", type=int, default=None)
    args = parser.parse_args()
    path = generate_dataset(config_path=args.config, n_episodes=args.episodes, episode_minutes=args.minutes)
    print(f"Wrote dataset: {path}")
