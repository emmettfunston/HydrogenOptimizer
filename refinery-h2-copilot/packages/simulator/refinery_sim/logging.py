from __future__ import annotations

from pathlib import Path

import pandas as pd

from refinery_schemas.schemas import EpisodeMetadata


def write_episode_logs(history: list[dict], metadata: EpisodeMetadata, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = f"episode_seed{metadata.seed}_{metadata.policy}_{metadata.duration_minutes}m"
    df = pd.DataFrame(history)
    csv_path = out_dir / f"{base}.csv"
    pq_path = out_dir / f"{base}.parquet"

    df.to_csv(csv_path, index=False)
    df.to_parquet(pq_path, index=False)

    meta_path = out_dir / f"{base}_meta.json"
    meta_path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    return csv_path, pq_path
