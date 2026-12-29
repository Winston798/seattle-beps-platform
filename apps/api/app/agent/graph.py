"""LangGraph state graph for the BEPS compliance agent.

`understand` asks the LLM for the intent and the building values stated in the request, then routes to one of
three paths:

- policy_question: hybrid retrieval, then an answer that must cite the retrieved passages.
- building_assessment: a fixed pipeline for one building: predict, search the regulation and retrofit documents
  in parallel, write the cited assessment, store the audit ticket. If required inputs are missing it stops at
  `missing_info` and stores nothing.
- scenario_analysis: what-if questions, comparisons and option ranking go to the planner loop
  (`agent_plan` <-> `agent_act`, see planner.py), where the LLM chooses the tools, their arguments and how many
  calls it needs, and whether an audit ticket is stored.

On every path the compliance status comes from the rule layer (services/beps_rules.py), not from the LLM.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import operator
import re
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agent import planner as P
from app.agent import tools as T
from app.agent.reporting import FIELD_DOC, TIMELINE_RULE, audit_document, prediction_warnings, to_passages, trace
from app.config import get_settings
from app.services.llm_client import HostedLLMClient
from app.services.rag_engine import RagEngine

import beps_features as bf

INTENTS = ("policy_question", "building_assessment", "scenario_analysis")

class AgentState(TypedDict, total=False):
    message: str
    building_input: dict
    intent: str
    building: dict
    prediction: dict
    regulation: list[dict]
    retrofit: list[dict]
    policy: dict
    answer: str
    citations: list[dict]
    audit: dict
    status: str
    warnings: list[str]
    missing_required: list[str]
    tool_trace: Annotated[list[dict], operator.add]
    # planner route (scenario_analysis)
    messages: list[dict]
    pending_calls: list[dict]
    rounds: int
    scenarios: dict
    evidence: list[dict]
    audits: list[dict]
    call_cache: dict
    scenario_summary: list[dict]

def _legal_types() -> list[str]:
    from app.services.inference import get_predictor
    return get_predictor().legal["primary_property_type"]

# Nodes
UNDERSTAND_PROMPT = """You route requests for a Seattle BEPS building-emissions audit assistant.
Return JSON: {{"intent": "policy_question" | "building_assessment" | "scenario_analysis", "building": {{...}}}}
- "building_assessment": the user wants ONE specific building assessed as it is: its emissions, BEPS compliance,
  deadlines, and/or a retrofit roadmap or recommendations for it. This is the default for a single building.
- "scenario_analysis": ONLY when the user explicitly asks for more than one estimate: a what-if change to the
  building ("what if we electrify / drop district steam / it were larger"), a comparison of two or more buildings,
  or a comparison / ranking of named options. Asking for a retrofit roadmap alone is NOT scenario_analysis.
- "policy_question": general questions about BEPS rules, targets, deadlines or retrofit practice (no specific building).
Extract into "building" ONLY values the user explicitly states for the (first / as-is) building (never guess, omit unknown keys):
  primary_property_type (must be one of: {types}), property_gfa_building (number, SF), year_built (int),
  has_natural_gas (bool), has_steam (bool, district steam), has_electricity (bool), number_of_floors,
  number_of_buildings, property_gfa_total, property_gfa_parking, neighborhood, building_type.
Hints: "all-electric" => has_natural_gas=false, has_steam=false, has_electricity=true.
"gas-heated" => has_natural_gas=true. Only set has_electricity when stated or implied by all-electric/gas+electric wording."""

async def understand(state: AgentState) -> dict:
    t0 = time.time()
    msg = state["message"]
    structured = {k: v for k, v in (state.get("building_input") or {}).items() if v is not None and v != ""}
    llm = HostedLLMClient()
    raw = await asyncio.to_thread(
        llm.chat, [{"role": "system", "content": UNDERSTAND_PROMPT.format(types=", ".join(_legal_types()))},
                   {"role": "user", "content": msg}], temperature=0.1, max_tokens=400, json_mode=True)
    try:
        parsed = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
    except Exception:
        parsed = {"intent": "policy_question", "building": {}}
    extracted = {k: v for k, v in (parsed.get("building") or {}).items() if k in bf.INPUT_FIELDS and v not in (None, "")}
    building = {**extracted, **structured}  # explicit form values win over text extraction
    intent = parsed.get("intent") if parsed.get("intent") in INTENTS else "policy_question"
    if intent == "policy_question" and structured:
        intent = "building_assessment"  # a submitted building form means the user wants it assessed
    if intent == "building_assessment" and not building:
        intent = "policy_question"
    return {"intent": intent, "building": building,
            "tool_trace": trace("understand", "llm", {"message": msg[:300]},
                                {"intent": intent, "extracted_from_text": extracted, "from_form": sorted(structured)}, t0)}

def route_intent(state: AgentState) -> str:
    return {"building_assessment": "predict", "scenario_analysis": "agent_plan"}.get(state["intent"], "policy_search")

async def policy_search(state: AgentState) -> dict:
    t0 = time.time()
    rows = await T.search_beps_knowledge.ainvoke({"query": state["message"], "scope": "all", "k": 5, "decompose": True})
    return {"regulation": rows, "tool_trace": trace(
        "search_beps_knowledge", "tool", {"query": state["message"][:300], "scope": "all"},
        {"passages": [f"{r['source']} p.{r['page']}" for r in rows]}, t0)}

async def compose_policy(state: AgentState) -> dict:
    t0 = time.time()
    rag = RagEngine()
    res = await asyncio.to_thread(rag.answer, state["message"], passages=to_passages(state["regulation"]))
    return {"answer": res["answer"], "citations": res["citations"], "status": "policy_answer",
            "policy": {"abstained": res["abstained"], "partial": res["partial"],
                       "hallucinated_removed": len(res["hallucinated_citations"])},
            "tool_trace": trace("compose_answer", "llm", {"passages": len(state["regulation"])},
                                {"abstained": res["abstained"], "citations": len(res["citations"])}, t0)}

async def predict(state: AgentState) -> dict:
    t0 = time.time()
    pred = await T.predict_building_emissions.ainvoke({"building": state["building"]})
    out = {k: pred.get(k) for k in ("status", "predicted_total_ghg_mtco2e", "estimated_ghgi_kgco2e_per_sf",
                                    "building_size_tier", "out_of_distribution", "missing_required_fields")}
    return {"prediction": pred, "tool_trace": trace("predict_building_emissions", "tool", state["building"], out, t0)}

def after_predict(state: AgentState) -> str:
    return "retrieve" if state["prediction"].get("status") == "ok" else "missing_info"

async def missing_info(state: AgentState) -> dict:
    pred = state["prediction"]
    missing = pred.get("missing_required_fields") or []
    invalid = pred.get("invalid_fields") or {}
    lines = []
    if missing:
        lines.append("I can't estimate emissions or open an audit yet. These required fields are missing "
                     "(no defaults are filled in):")
        lines += [f"- `{f}`: {FIELD_DOC.get(f, f)}" for f in missing]
    if invalid:
        lines.append("These fields have invalid values:")
        lines += [f"- `{f}`: {why}" for f, why in invalid.items()]
        if "primary_property_type" in invalid:
            lines.append("Supported property types: " + ", ".join(_legal_types()))
    provided = pred.get("input_audit", {}).get("user_provided", [])
    if provided:
        lines.append("Fields received so far: " + ", ".join(provided))
    lines.append("Add them and send the request again.")
    return {"answer": "\n".join(lines), "status": "insufficient_info", "missing_required": missing, "citations": []}

async def retrieve(state: AgentState) -> dict:
    t0 = time.time()
    pred = state["prediction"]
    a = pred["beps_assessment"]
    ptype = state["building"].get("primary_property_type")
    reg_q = (f"BEPS GHGI target for {a['beps_activity_type']} buildings 2031-2035 and later intervals; compliance "
             f"timeline for building size {pred['building_size_tier']}; benchmarking verification and GHG report; "
             f"all-electric exemption; alternative compliance payment; emissions factors natural gas electricity")
    fuel = "natural gas" if state["building"].get("has_natural_gas") else ("district steam" if state["building"].get("has_steam") else "electric")
    ret_q = (f"EPA staged approach building upgrade retrocommissioning lighting supplemental loads air distribution "
             f"heating and cooling systems for {ptype} building with {fuel} heating")
    reg, ret = await asyncio.gather(
        T.search_beps_knowledge.ainvoke({"query": reg_q, "scope": "regulation", "k": 4}),
        T.search_beps_knowledge.ainvoke({"query": ret_q, "scope": "retrofit", "k": 4}))
    return {"regulation": reg, "retrofit": ret, "tool_trace":
            trace("search_beps_knowledge", "tool", {"query": reg_q, "scope": "regulation"},
                  {"passages": [f"{r['source']} p.{r['page']}" for r in reg]}, t0)
            + trace("search_beps_knowledge", "tool", {"query": ret_q, "scope": "retrofit"},
                    {"passages": [f"{r['source']} p.{r['page']}" for r in ret]}, t0)}

COMPOSE_PROMPT = """You are a Seattle BEPS compliance pre-assessment assistant writing for property managers.
You receive FACTS (model estimate + deterministic BEPS rule evaluation) and CONTEXT passages from official PDFs.
Rules:
1. Use the numbers in FACTS exactly; do not recompute or change the compliance status.
2. Any regulatory number, date, exemption, payment or retrofit step taken from CONTEXT must end with
   [Source: <filename>, p.<page>] exactly as shown in the passage header. Never cite anything not in CONTEXT.
3. """ + TIMELINE_RULE + """
4. Structure (concise, <= 300 words): (a) estimate & what it means vs. the 2031-2035 target, (b) compliance timeline,
   (c) staged retrofit roadmap following the EPA staged approach, tailored to the fuel type,
   (d) one line on what a Qualified Person / on-site audit should verify.
5. The estimate comes from a statistical model with the uncertainty band in FACTS; say it is a pre-assessment.
6. Describe compliance paths, payments and future targets only as worded in CONTEXT. Targets for 2036 and
   later are listed for planning; mention that they may be revised by rule only if CONTEXT says so.
7. Always write the answer in English, even when the user writes in another language. Do not repeat the input list (it is shown separately)."""

async def compose_assessment(state: AgentState) -> dict:
    t0 = time.time()
    pred, a = state["prediction"], state["prediction"]["beps_assessment"]
    facts = {
        "predicted_total_ghg_mtco2e": pred["predicted_total_ghg_mtco2e"],
        "prediction_range_mtco2e_80pct_p10_to_p90": pred["prediction_interval_mtco2e"],
        "estimated_ghgi_kgco2e_per_sf": pred["estimated_ghgi_kgco2e_per_sf"],
        "uncertainty_band_pct": pred["prediction_uncertainty_band_pct"],
        "beps_covered": pred["beps_covered"], "size_tier": pred["building_size_tier"],
        "is_all_electric": pred["is_all_electric"], "out_of_distribution": pred["out_of_distribution"],
        **{k: a[k] for k in ("beps_activity_type", "target_ghgit_kgco2e_per_sf", "future_targets_kgco2e_per_sf",
                             "gap_to_target_pct", "compliance_status", "status_reason", "flags",
                             "verification_report_deadline", "first_target_deadline", "schedule", "net_zero_interval")},
        "building": state["building"],
    }
    passages = to_passages(state["regulation"] + state["retrofit"])
    ctx = RagEngine.format_context(passages)
    sys_p = COMPOSE_PROMPT.format(today=dt.date.today().isoformat())
    user = f"FACTS:\n{json.dumps(facts, ensure_ascii=False, indent=1)}\n\nCONTEXT:\n{ctx}\n\nUSER REQUEST: {state['message']}\n\nWrite the answer in English, whatever language the request is in."
    raw = await asyncio.to_thread(HostedLLMClient().chat, [{"role": "system", "content": sys_p},
                                                           {"role": "user", "content": user}],
                                  temperature=0.1, max_tokens=1800)
    valid, bad = RagEngine.validate_citations(raw, passages)
    for h in bad:
        raw = re.sub(rf"\[Source:\s*{re.escape(h['source'])}\s*,\s*p\.?\s*{h['page']}\s*\]",
                     "[citation removed: not in retrieved evidence]", raw, flags=re.IGNORECASE)
    return {"answer": raw, "citations": valid, "tool_trace": trace(
        "compose_answer", "llm", {"passages": len(passages)},
        {"citations": len(valid), "hallucinated_removed": len(bad)}, t0)}

async def persist_audit(state: AgentState) -> dict:
    t0 = time.time()
    pred, a = state["prediction"], state["prediction"]["beps_assessment"]
    audit = audit_document(building=state["building"], message=state["message"], prediction=pred,
                           summary=state.get("answer", ""), citations=state.get("citations", []),
                           origin="audit_pipeline")
    try:
        res = await T.persist_compliance_audit.ainvoke({"audit": audit})
        return {"audit": res, "tool_trace": trace("persist_compliance_audit", "tool",
                                                  {"compliance_status": a["compliance_status"]}, res, t0)}
    except Exception as exc:  # MongoDB down must not crash the request
        return {"audit": {"audit_id": None, "error": str(exc)[:200], "compliance_status": a["compliance_status"]},
                "warnings": [f"audit persistence failed: {str(exc)[:120]}"],
                "tool_trace": trace("persist_compliance_audit", "tool", {"compliance_status": a["compliance_status"]},
                                    {"error": str(exc)[:200]}, t0, status="error")}

def transparency_block(state: AgentState) -> tuple[str, list[str]]:
    """Deterministic header: which inputs came from the user, which optional ones are empty, and warnings."""
    pred = state["prediction"]
    ia = pred["input_audit"]
    lines = ["**Inputs**",
             "- Provided by you: " + ", ".join(f"`{f}`" for f in ia["user_provided"]),
             "- Optional fields left empty (treated as missing, no defaults): "
             + (", ".join(f"`{f}`" for f in ia["missing_optional"]) or "none")]
    if ia.get("ignored_fields"):
        lines.append("- Ignored fields outside the input contract (leakage guard): " + ", ".join(ia["ignored_fields"]))
    warnings = prediction_warnings(pred)
    return "\n".join(lines + warnings), warnings

async def finalize(state: AgentState) -> dict:
    block, warnings = transparency_block(state)
    pred, audit = state["prediction"], state.get("audit") or {}
    head = (f"**Estimate:** about {pred['predicted_total_ghg_mtco2e']:,} MTCO2e/yr, GHGI about "
            f"{pred['estimated_ghgi_kgco2e_per_sf']} kgCO2e/SF/yr (±{pred['prediction_uncertainty_band_pct']}%), "
            f"size tier {pred['building_size_tier']}.")
    tail = f"\n\n**Audit ticket:** `{audit.get('audit_id')}`, status **{audit.get('compliance_status')}**"
    return {"answer": f"{block}\n\n{head}\n\n{state['answer']}{tail}", "status": "ok",
            "warnings": (state.get("warnings") or []) + warnings}

# Graph
def build_graph():
    g = StateGraph(AgentState)
    # shared entry
    g.add_node("understand", understand)
    # route 1: policy question
    g.add_node("policy_search", policy_search)
    g.add_node("compose_policy", compose_policy)
    # route 2: standard single-building audit (fixed pipeline)
    g.add_node("predict", predict)
    g.add_node("missing_info", missing_info)
    g.add_node("retrieve", retrieve)
    g.add_node("compose_assessment", compose_assessment)
    g.add_node("persist_audit", persist_audit)
    g.add_node("finalize", finalize)
    # route 3: open-ended analysis, LLM-planned tool loop
    g.add_node("agent_plan", P.agent_plan)
    g.add_node("agent_act", P.agent_act)
    g.add_node("agent_finalize", P.agent_finalize)

    g.add_edge(START, "understand")
    g.add_conditional_edges("understand", route_intent,
                            {"predict": "predict", "policy_search": "policy_search", "agent_plan": "agent_plan"})
    g.add_edge("policy_search", "compose_policy")
    g.add_edge("compose_policy", END)
    g.add_conditional_edges("predict", after_predict, {"retrieve": "retrieve", "missing_info": "missing_info"})
    g.add_edge("missing_info", END)
    g.add_edge("retrieve", "compose_assessment")
    g.add_edge("compose_assessment", "persist_audit")
    g.add_edge("persist_audit", "finalize")
    g.add_edge("finalize", END)
    g.add_conditional_edges("agent_plan", P.after_plan, {"agent_act": "agent_act", "agent_finalize": "agent_finalize"})
    g.add_edge("agent_act", "agent_plan")
    g.add_edge("agent_finalize", END)
    return g.compile()

_graph = None

def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph

def degraded_response(message: str, building_input: dict | None, reason: str) -> dict:
    """No LLM key (or provider down): structured, non-crashing reply with a model-only prediction if possible."""
    from app.services.inference import get_predictor

    building = {k: v for k, v in (building_input or {}).items() if v is not None and v != ""}
    pred = get_predictor().predict(building, get_settings().borderline_band_pct) if building else None
    text = ("The LLM service is not configured or not reachable (LLM_API_KEY missing or provider down), so the "
            "agent and the regulation search are unavailable.")
    if pred and pred.get("status") == "ok":
        text += (f" Model-only estimate: about {pred['predicted_total_ghg_mtco2e']} MTCO2e, GHGI about "
                 f"{pred['estimated_ghgi_kgco2e_per_sf']}, rule status "
                 f"{pred['beps_assessment']['compliance_status']} (no audit created).")
    elif pred:
        text += " The model cannot run either; missing required fields: " + \
            ", ".join(pred.get("missing_required_fields") or list((pred.get("invalid_fields") or {}).keys()))
    return {"status": "degraded", "agent_response": text, "prediction_result": pred, "reason": reason,
            "building_input": building or None,
            "tool_trace": [{"step": "degraded", "type": "system", "input": {}, "output": {"reason": reason}, "status": "ok",
                            "duration_ms": 0}]}
