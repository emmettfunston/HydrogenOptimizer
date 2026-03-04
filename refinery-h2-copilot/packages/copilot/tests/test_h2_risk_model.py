from __future__ import annotations

import pandas as pd

from refinery_copilot.models.h2_constraint_risk import build_feature_frame, infer_h2_constraint_risk


def test_build_feature_frame_with_required_tags() -> None:
    df = pd.DataFrame(
        {
            "H2_Header_Pressure": [16.0, 15.8, 15.6],
            "H2_Production_Flow": [10.0, 9.9, 9.8],
            "H2_Purity": [0.92, 0.915, 0.91],
            "PSA_Recovery": [0.9, 0.899, 0.898],
            "H2_Compressor_Load": [0.7, 0.75, 0.8],
            "H2_Compressor_Limit_Flag": [False, False, True],
            "HC_Makeup_H2_Flow": [4.0, 4.1, 4.3],
            "DHT_Makeup_H2_Flow": [3.5, 3.6, 3.8],
        }
    )
    x, cols = build_feature_frame(df)
    assert len(cols) > 8
    assert "H2_Header_Pressure_mean_15" in cols
    assert x.isna().sum().sum() == 0


def test_infer_risk_fallback_shape() -> None:
    df = pd.DataFrame(
        {
            "H2_Header_Pressure": [15.5] * 20,
            "H2_Production_Flow": [10.1] * 20,
            "H2_Purity": [0.91] * 20,
            "PSA_Recovery": [0.89] * 20,
            "H2_Compressor_Load": [0.97] * 20,
            "H2_Compressor_Limit_Flag": [True] * 20,
            "HC_Makeup_H2_Flow": [4.2] * 20,
            "DHT_Makeup_H2_Flow": [3.9] * 20,
        }
    )
    resp = infer_h2_constraint_risk(df, artifact=None)
    assert 0.0 <= resp.forecast.p_below_threshold <= 1.0
    assert len(resp.explanation.top_features) > 0
