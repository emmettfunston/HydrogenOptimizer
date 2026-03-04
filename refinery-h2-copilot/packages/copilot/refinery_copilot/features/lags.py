from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_lag_minutes(x: pd.Series, y: pd.Series, max_lag: int = 60) -> int:
    if len(x) < 10 or len(y) < 10:
        return 0
    x = x.fillna(method="ffill").fillna(method="bfill").to_numpy()
    y = y.fillna(method="ffill").fillna(method="bfill").to_numpy()
    best_lag = 0
    best_corr = -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            a, b = x[:lag], y[-lag:]
        elif lag > 0:
            a, b = x[lag:], y[:-lag]
        else:
            a, b = x, y
        if len(a) < 5:
            continue
        corr = np.corrcoef(a, b)[0, 1]
        if np.isfinite(corr) and abs(corr) > best_corr:
            best_corr = abs(corr)
            best_lag = lag
    return best_lag
