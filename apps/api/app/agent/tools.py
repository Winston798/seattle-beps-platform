"""The three core agent tools (LangChain tool definitions, invoked by the LangGraph workflow)."""
from __future__ import annotations

import asyncio
from typing import Any, Literal

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field, model_validator

from app.config import get_settings
from app.schemas import BuildingInput
from app.services.mongo_store import get_store
from app.services.rag_engine import RagEngine

# Tests inject ``httpx.ASGITransport(app=app)`` here so the tool reaches the in-process API.
HTTP_TRANSPORT: httpx.AsyncBaseTransport | None = None

REGULATION_SOURCES = ["BEPS-Policy-Guide.pdf", "BEPS-GHGI-Targets.pdf"]
RETROFIT_SOURCES = ["EPA_BUM.pdf"]

@tool
async def predict_building_emissions(building: dict[str, Any]) -> dict:
    """Estimate a building's annual total GHG emissions (MTCO2e) and GHGI (kgCO2e/SF/yr) from its pre-audit
    profile by calling POST /api/v1/predict. Returns OOD flags, BEPS size tier, input transparency and, when
    required fields are missing, status='insufficient_info' with the list of missing fields."""
    s = get_settings()
    async with httpx.AsyncClient(base_url=s.api_self_url, transport=HTTP_TRANSPORT, timeout=60) as client:
        r = await client.post("/api/v1/predict", json=building)
        r.raise_for_status()
        return r.json()

@tool
async def search_beps_knowledge(query: str, scope: str = "all", k: int = 4, decompose: bool = False) -> list[dict]:
    """Search the BEPS policy guide, the BEPS GHGI-target/emissions-factor tables and the EPA ENERGY STAR Building
    Upgrade Manual. scope: 'regulation' (BEPS documents), 'retrofit' (EPA manual) or 'all'. Returns passages with
    source, page and text for citation."""
    rag = RagEngine()
    sources = {"regulation": REGULATION_SOURCES, "retrofit": RETROFIT_SOURCES}.get(scope)

    def _run() -> list[dict]:
        if decompose and not sources:
            passages, _ = rag.retrieve_multi(query, k=k)
        else:
            passages = rag.retrieve(query, k=k, sources=sources)
        return [p.as_dict() for p in passages]

    return await asyncio.to_thread(_run)

@tool
async def persist_compliance_audit(audit: dict[str, Any]) -> dict:
    """Persist a structured compliance audit ticket into MongoDB `compliance_audits`. Returns the unique
    audit_id and the compliance status (COMPLIANT / BORDERLINE_REVIEW / NON_COMPLIANT_ACTION_REQUIRED)."""
    return await asyncio.to_thread(get_store().insert_audit, audit)

ALL_TOOLS = [predict_building_emissions, search_beps_knowledge, persist_compliance_audit]

# Planner-facing tool contracts
# The planner (agent/planner.py) lets the LLM choose these three tools itself. The LLM sees the argument
# schemas below; each call is validated with Pydantic and then executed through the core tools above, so
# the model, the RAG engine and MongoDB are always reached through one code path.
class PredictScenarioArgs(BaseModel):
    """Estimate annual GHG emissions and GHGI for ONE scenario and evaluate it against the BEPS targets with
    deterministic rules. Call once per scenario; independent scenarios can be requested in parallel.
    kind='baseline_variant': the user's baseline building plus `overrides` (no overrides = the as-is building;
    overrides = only the fields a what-if changes, e.g. electrification). kind='separate_building': another
    building the user described in the message, given in full in `building`."""
    scenario_label: str = Field(..., min_length=1, max_length=60,
                                description="Short unique name, e.g. 'As-is' or 'Electrified (no gas)'")
    kind: Literal["baseline_variant", "separate_building"] = "baseline_variant"
    overrides: BuildingInput | None = Field(None, description="baseline_variant only: fields the what-if changes")
    building: BuildingInput | None = Field(None, description="separate_building only: that building's profile, "
                                                             "exactly as the user described it")

    @model_validator(mode="after")
    def _kind_matches_payload(self):
        if self.kind == "separate_building" and self.building is None:
            raise ValueError("separate_building requires `building`")
        if self.kind == "baseline_variant" and self.building is not None:
            raise ValueError("baseline_variant takes `overrides`, not `building` (the baseline is supplied by the system)")
        return self

class SearchKnowledgeArgs(BaseModel):
    """Retrieve passages from the official knowledge base. scope='regulation': BEPS policy guide and GHGI
    target / emissions-factor tables; scope='retrofit': EPA ENERGY STAR Building Upgrade Manual;
    scope='all': both. Every regulatory number, date, payment, exemption or retrofit step in the final
    answer must come from a passage returned by this tool."""
    query: str = Field(..., min_length=3, max_length=400, description="Focused English search query")
    scope: Literal["regulation", "retrofit", "all"] = "all"

class PersistAuditArgs(BaseModel):
    """Write a compliance audit ticket for ONE scenario that predict_building_emissions has already estimated
    successfully. The status (COMPLIANT / BORDERLINE_REVIEW / NON_COMPLIANT_ACTION_REQUIRED) is taken from the
    rule evaluation, never from you. Record real buildings the user asked to assess (normally the as-is
    scenario); do not record hypothetical variants unless the user explicitly asks."""
    scenario_label: str = Field(..., description="Label of an already predicted scenario")
    rationale: str = Field(..., max_length=300, description="One sentence: why this record is being created")

PLANNER_TOOL_ARGS: dict[str, type[BaseModel]] = {
    "predict_building_emissions": PredictScenarioArgs,
    "search_beps_knowledge": SearchKnowledgeArgs,
    "persist_compliance_audit": PersistAuditArgs,
}

_DROP_KEYS = {"title", "example", "examples", "default"}

def _llm_schema(schema: dict) -> dict:
    """Turn a Pydantic JSON schema into a compact function-calling schema: inline local `$ref`s (some
    OpenAI-compatible providers reject them), collapse `X | None` to `X`, and close object schemas so the
    model does not invent extra keys."""
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(v) for v in node]
        if not isinstance(node, dict):
            return node
        any_of = node.get("anyOf")
        if any_of and len(any_of) == 2 and {"type": "null"} in any_of:
            node = {**next(o for o in any_of if o != {"type": "null"}),
                    **{k: v for k, v in node.items() if k != "anyOf"}}
        if "$ref" in node:
            target = dict(defs[node["$ref"].split("/")[-1]])
            target.update({k: v for k, v in node.items() if k != "$ref"})  # field-level description wins
            node = target
        out = {k: walk(v) for k, v in node.items() if k not in _DROP_KEYS}
        if out.get("type") == "object" and "properties" in out:
            out["additionalProperties"] = False
        if isinstance(out.get("description"), str):
            out["description"] = " ".join(out["description"].split())
        return out

    out = walk(schema)
    out.pop("description", None)  # the model docstring is already the function description
    return out

def planner_tool_specs() -> list[dict]:
    """OpenAI function-calling specs for the planner, generated from the Pydantic contracts above."""
    return [{"type": "function", "function": {"name": name, "description": " ".join((model.__doc__ or "").split()),
                                              "parameters": _llm_schema(model.model_json_schema())}}
            for name, model in PLANNER_TOOL_ARGS.items()]
