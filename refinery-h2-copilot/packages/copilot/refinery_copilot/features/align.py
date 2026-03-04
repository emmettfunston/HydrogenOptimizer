from __future__ import annotations

import pandas as pd


def align_to_minute(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "ts" not in df.columns:
        return df
    out = df.copy()
    out = out.set_index("ts").sort_index()
    out = out.resample("1min").ffill().bfill()
    return out.reset_index()
