from pathlib import Path

import yaml

from refinery_training.dataset_generator import generate_dataset


def test_dataset_generation_smoke(tmp_path: Path) -> None:
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg["data"]["output_parquet"] = str(tmp_path / "training_dataset.parquet")
    tmp_cfg = tmp_path / "config.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    path = generate_dataset(
        config_path=tmp_cfg,
        n_episodes=2,
        episode_minutes=120,
    )
    assert Path(path).exists()
