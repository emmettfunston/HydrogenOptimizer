from __future__ import annotations

from pathlib import Path

import joblib


def load_model_bundle(artifact_dir: str) -> dict | None:
    path = Path(artifact_dir) / "model_bundle.joblib"
    if not path.exists():
        return None
    try:
        bundle = joblib.load(path)
        req = {"h2_risk_model", "h2_inventory_models", "quality_model", "feature_columns", "horizon_minutes"}
        if not req.issubset(set(bundle.keys())):
            return None
        return bundle
    except Exception:
        return None
