"""Request / response contracts. Every input field is Optional on purpose: a missing REQUIRED field must yield
a structured ``insufficient_info`` response (never a silent default, never an opaque 422)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class BuildingInput(BaseModel):
    """Pre-audit building profile. Unknown extra keys are accepted but IGNORED and reported back
    (``input_audit.ignored_fields``) so that metered-energy fields can never leak into the model."""
    model_config = ConfigDict(extra="allow", json_schema_extra={"example": {
        "primary_property_type": "Office", "property_gfa_building": 250000, "year_built": 1985,
        "has_natural_gas": True, "has_steam": False, "has_electricity": True}})

    # required (API-enforced)
    primary_property_type: str | None = Field(None, description="ESPM primary property type, e.g. 'Office'")
    property_gfa_building: float | None = Field(None, description="Building gross floor area excl. parking (SF)")
    year_built: int | None = None
    has_natural_gas: bool | None = None
    has_steam: bool | None = Field(None, description="Connected to district steam (CenTrio)")
    has_electricity: bool | None = None
    # optional (may stay empty; handled natively by the tree model)
    building_type: str | None = None
    number_of_buildings: float | None = None
    number_of_floors: float | None = None
    property_gfa_total: float | None = None
    property_gfa_parking: float | None = None
    neighborhood: str | None = None


class InputAudit(BaseModel):
    user_provided: list[str]
    missing_optional: list[str]
    missing_required: list[str] = []
    ignored_fields: list[str] = []
    normalized_values: dict[str, Any] = {}


class OODInfo(BaseModel):
    field: str
    value: Any
    reason: str


class BepsAssessment(BaseModel):
    beps_activity_type: str
    activity_mapping_exact: bool
    target_interval: str
    target_ghgit_kgco2e_per_sf: float
    future_targets_kgco2e_per_sf: dict[str, float]
    gap_to_target_pct: float | None
    borderline_band_pct: float
    compliance_status: str
    status_reason: str
    flags: list[str]
    first_target_deadline: str | None
    verification_report_deadline: str | None
    schedule: list[dict]
    net_zero_interval: str
    rule_sources: dict[str, str]


class PredictResponse(BaseModel):
    status: Literal["ok", "insufficient_info", "invalid_input"]
    confidence: Literal["high", "medium", "low"]
    message: str | None = None
    missing_required_fields: list[str] = []
    invalid_fields: dict[str, str] = {}
    allowed_values: dict[str, list[str]] | None = None
    predicted_total_ghg_mtco2e: float | None = None
    estimated_ghgi_kgco2e_per_sf: float | None = None
    prediction_uncertainty_band_pct: float | None = None
    prediction_interval_mtco2e: dict[str, float] | None = None
    beps_covered: bool | None = None
    building_size_tier: str | None = None
    is_all_electric: bool | None = None
    out_of_distribution: bool | None = None
    ood_details: list[OODInfo] = []
    compliance_flag: str | None = None
    beps_assessment: BepsAssessment | None = None
    input_audit: InputAudit
    model_version: str | None = None


class QARequest(BaseModel):
    question: str = Field(..., min_length=3)
    k: int = Field(5, ge=1, le=10)


class Citation(BaseModel):
    source: str
    page: int
    doc_title: str | None = None
    snippet: str | None = None
    score: float | None = None


class QAResponse(BaseModel):
    status: Literal["ok", "abstained", "degraded"]
    answer: str
    citations: list[Citation] = []
    abstained: bool = False
    partial: bool = False
    hallucinated_citations_removed: int = 0
    search_queries: list[str] = []
    retrieved: list[dict] = []
    message: str | None = None


class AgentRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User request in natural language")
    building_input: BuildingInput | None = Field(None, description="Optional structured building profile")
    session_id: str | None = None


class AgentResponse(BaseModel):
    status: Literal["ok", "insufficient_info", "policy_answer", "degraded", "error"]
    interaction_id: str | None = None
    intent: str | None = None
    agent_response: str
    building_input: dict | None = None
    prediction_result: dict | None = None
    compliance_status: str | None = None
    audit_id: str | None = None
    citations: list[Citation] = []
    tool_trace: list[dict] = []
    warnings: list[str] = []
    missing_required_fields: list[str] = []
    scenarios: list[dict] = Field([], description="scenario_analysis route: every scenario the planner estimated, "
                                                  "with the fields it changed relative to the user's input")
    audits: list[dict] = Field([], description="All audit tickets created by this request (audit_id is the first)")
