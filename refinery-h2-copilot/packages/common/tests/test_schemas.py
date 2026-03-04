from datetime import UTC, datetime

from refinery_schemas.schemas import ConstraintEnvelope, ConstraintRiskResponse, Recommendation, TagSnapshot


def test_tag_snapshot_validation() -> None:
    snap = TagSnapshot(
        ts=datetime.now(tz=UTC),
        minute=1,
        H=400,
        P=10,
        C_total=8,
        C_cr=4,
        C_ht=4,
        H_min=350,
        H_max=600,
        a_cr=0.9,
        a_ht=0.92,
        f_hx=0.1,
        s_cr=0.5,
        s_ht=0.6,
        F_cr=80,
        F_ht=70,
        S_true=9,
        S_lab=None,
        S_spec=10,
        Pi=100,
        E=12,
        pen_H2=0,
        pen_spec=0,
        pen_give=1,
        H2_Header_Pressure=17.5,
        H2_Production_Flow=10.2,
        H2_Purity=0.91,
        PSA_Recovery=0.88,
        H2_Compressor_Load=0.74,
        H2_Compressor_Limit_Flag=False,
        HC_Makeup_H2_Flow=4.2,
        DHT_Makeup_H2_Flow=3.7,
        H2_Purge_Flow=0.3,
    )
    assert snap.H2_scarcity is False


def test_constraint_defaults() -> None:
    c = ConstraintEnvelope()
    assert c.H_safe > 0


def test_recommendation_refusal_shape() -> None:
    r = Recommendation(
        ts=datetime.now(tz=UTC),
        feasible=False,
        confidence=0.0,
        uncertainty=1.0,
        refusal_reason="no safe recommendation",
    )
    assert r.advisory_only


def test_constraint_risk_response_shape() -> None:
    r = ConstraintRiskResponse.model_validate(
        {
            "forecast": {
                "timestamp": datetime.now(tz=UTC),
                "horizon_min": 60,
                "p_below_threshold": 0.42,
                "q_pressure_low": {"p10": 15.1, "p50": 16.0, "p90": 17.2},
                "confidence": 0.77,
            },
            "explanation": {
                "top_features": [{"name": "H2_Compressor_Load", "value": 0.94, "contribution": 0.18}],
                "notes": ["load near limit"],
            },
            "recommended_actions_stub": ["reduce HC severity"],
        }
    )
    assert r.forecast.horizon_min == 60
