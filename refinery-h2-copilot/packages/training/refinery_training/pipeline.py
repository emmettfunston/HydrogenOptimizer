from __future__ import annotations

import argparse

from .dataset_generator import generate_dataset
from .evaluation import run_evaluation
from .training_pipeline import train_models


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end training pipeline")
    parser.add_argument("--config", default="packages/training/config.yaml")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--minutes", type=int, default=None)
    args = parser.parse_args()

    dataset = generate_dataset(config_path=args.config, n_episodes=args.episodes, episode_minutes=args.minutes)
    print(f"dataset={dataset}")

    models = train_models(config_path=args.config)
    print({k: str(v) for k, v in models.items()})

    eval_summary = run_evaluation(config_path=args.config)
    print(eval_summary)


if __name__ == "__main__":
    main()
