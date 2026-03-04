from __future__ import annotations

import pandas as pd


def segment_mode(df: pd.DataFrame) -> str:
    if df.empty:
        return "unknown"
    recent = df.tail(30)
    h_low = (recent["H"] < recent["H_min"] + 20).mean() > 0.2
    offspec = recent.get("offspec", pd.Series(dtype=bool)).mean() > 0.05
    if h_low and offspec:
        return "constrained"
    if h_low:
        return "h2_tight"
    if offspec:
        return "quality_tight"
    return "normal"
