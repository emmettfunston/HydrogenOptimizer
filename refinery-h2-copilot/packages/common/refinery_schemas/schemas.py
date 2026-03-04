from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TagSnapshot(BaseModel):
    model_config = ConfigDict(extra="allow")

    ts: datetime
    minute: int = Field(ge=0)
    H: float
    P: float
    C_total: float
    C_cr: float
    C_ht: float
    H_min: float
    H_max: float
    a_cr: float = Field(ge=0.0, le=1.0)
    a_ht: float = Field(ge=0.0, le=1.0)
    f_hx: float = Field(ge=0.0, le=1.0)
    s_cr: float = Field(ge=0.0, le=1.0)
    s_ht: float = Field(ge=0.0, le=1.0)
    F_cr: float = Field(ge=0.0)
    F_ht: float = Field(ge=0.0)
    S_true: float = Field(ge=0.0)
    S_lab: float | None = Field(default=None, ge=0.0)
    S_spec: float = Field(ge=0.0)
    Pi: float
    E: float
    pen_H2: float = Field(ge=0.0)
    pen_spec: float = Field(ge=0.0)
    pen_give: float = Field(ge=0.0)
    H2_Header_Pressure: float = Field(description="bar_g")
    H2_Production_Flow: float = Field(description="kmol/min")
    H2_Purity: float = Field(ge=0.0, le=1.0, description="mol_frac")
    PSA_Recovery: float = Field(ge=0.0, le=1.0, description="ratio")
    H2_Compressor_Load: float = Field(ge=0.0, le=1.0, description="ratio")
    H2_Compressor_Limit_Flag: bool
    HC_Makeup_H2_Flow: float = Field(description="kmol/min")
    DHT_Makeup_H2_Flow: float = Field(description="kmol/min")
    H2_Purge_Flow: float = Field(default=0.0, ge=0.0, description="kmol/min")
    H2_scarcity: bool = False
    offspec: bool = False
    constraint_hit: bool = False


class TagDefinition(BaseModel):
    name: str
    unit: str
    description: str


class TagMap(BaseModel):
    namespace: str
    tags: list[TagDefinition]


class Forecast(BaseModel):
    ts: datetime
    horizon_minutes: int = Field(gt=0)
    metric: str
    p10: list[float]
    p50: list[float]
    p90: list[float]
    risk_probability: float = Field(ge=0.0, le=1.0)
    uncertainty_score: float = Field(ge=0.0, le=1.0)


class Recommendation(BaseModel):
    ts: datetime
    advisory_only: bool = True
    feasible: bool
    action: dict[str, float] | None = None
    delta: dict[str, float] | None = None
    expected_delta_profit: float = 0.0
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty: float = Field(ge=0.0, le=1.0)
    active_constraints: list[str] = Field(default_factory=list)
    why: list[str] = Field(default_factory=list)
    refusal_reason: str | None = None


class ConstraintEnvelope(BaseModel):
    s_cr_min: float = 0.0
    s_cr_max: float = 1.0
    s_ht_min: float = 0.0
    s_ht_max: float = 1.0
    F_cr_min: float = 0.0
    F_cr_max: float = 120.0
    F_ht_min: float = 0.0
    F_ht_max: float = 120.0

    ramp_s: float = Field(default=0.03, gt=0.0)
    ramp_f: float = Field(default=2.0, gt=0.0)

    H_safe: float = Field(default=380.0, gt=0.0)
    S_margin_base: float = Field(default=5.0, ge=0.0)
    S_uncertainty_k: float = Field(default=25.0, ge=0.0)


class EpisodeMetadata(BaseModel):
    seed: int
    duration_minutes: int
    speed: float
    policy: str
    applied_advisory: bool
    params: dict[str, Any]


class EpisodeResult(BaseModel):
    metadata: EpisodeMetadata
    total_profit: float
    scarcity_minutes: int
    offspec_minutes: int
    giveaway: float
    energy_total: float
    constraint_hits: int


class FeatureContribution(BaseModel):
    name: str
    value: float
    contribution: float


class H2RiskForecast(BaseModel):
    timestamp: datetime
    horizon_min: int = Field(gt=0)
    p_below_threshold: float = Field(ge=0.0, le=1.0)
    q_pressure_low: dict[str, float]
    confidence: float = Field(ge=0.0, le=1.0)


class H2RiskExplanation(BaseModel):
    top_features: list[FeatureContribution]
    notes: list[str] = Field(default_factory=list)


class ConstraintRiskResponse(BaseModel):
    forecast: H2RiskForecast
    explanation: H2RiskExplanation
    recommended_actions_stub: list[str] = Field(default_factory=list)
    recent_risk: list[float] = Field(default_factory=list)
