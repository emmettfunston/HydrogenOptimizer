from __future__ import annotations

import numpy as np
import pandas as pd


def drift_score(df: pd.DataFrame) -> float:
    if df.empty or len(df) < 120 or "S_lab" not in df.columns:
        return 0.4
    d = df.copy()
    d = d[d["S_lab"].notna()]
    if len(d) < 8:
        return 0.35
    resid = (d["S_lab"] - d["S_true"]).to_numpy()
    mu = np.mean(resid)
    sig = np.std(resid) + 1e-6
    z = float(abs(mu) / sig)
    return float(max(0.0, min(1.0, z / 3.0)))
