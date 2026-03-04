from __future__ import annotations

import pandas as pd

FEATURE_COLS = [
    "H_inventory",
    "H2_production",
    "H2_consumption_cracker",
    "H2_consumption_treater",
    "severity_cracker",
    "severity_treater",
    "feed_cracker",
    "feed_treater",
    "catalyst_activity_cracker",
    "catalyst_activity_treater",
    "fouling_factor",
    "quality_true",
    "quality_lab",
    "energy_cost",
    "dH",
    "balance",
    "rolling_H_15",
    "rolling_balance_15",
]


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=FEATURE_COLS)

    w = pd.DataFrame(
        {
            "H_inventory": df.get("H", 0.0),
            "H2_production": df.get("P", 0.0),
            "H2_consumption_cracker": df.get("C_cr", 0.0),
            "H2_consumption_treater": df.get("C_ht", 0.0),
            "severity_cracker": df.get("s_cr", 0.0),
            "severity_treater": df.get("s_ht", 0.0),
            "feed_cracker": df.get("F_cr", 0.0),
            "feed_treater": df.get("F_ht", 0.0),
            "catalyst_activity_cracker": df.get("a_cr", 1.0),
            "catalyst_activity_treater": df.get("a_ht", 1.0),
            "fouling_factor": df.get("f_hx", 0.0),
            "quality_true": df.get("S_true", 0.0),
            "quality_lab": df.get("S_lab", 0.0),
            "energy_cost": df.get("E", 0.0),
        }
    )
    w["quality_lab"] = w["quality_lab"].ffill().bfill().fillna(w["quality_true"])
    w["dH"] = w["H_inventory"].diff().fillna(0.0)
    w["balance"] = w["H2_production"] - (w["H2_consumption_cracker"] + w["H2_consumption_treater"])
    w["rolling_H_15"] = w["H_inventory"].rolling(15, min_periods=1).mean()
    w["rolling_balance_15"] = w["balance"].rolling(15, min_periods=1).mean()

    return w.reindex(columns=FEATURE_COLS, fill_value=0.0)
