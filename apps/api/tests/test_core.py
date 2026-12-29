"""Minimal regression suite for the BEPS platform API.

Runs fully offline: no LLM key (forces the degraded path), MongoDB replaced by mongomock,
vector-store auto-ingest disabled.   Run:  pytest apps/api/tests/test_core.py -q
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from collections import Counter
from pathlib import Path

# ---- environment must be fixed BEFORE the app (and its cached settings) is imported
os.environ["LLM_API_KEY"] = ""          # env var beats .env -> no LLM available
os.environ["AUTO_INGEST"] = "false"
os.environ["CHROMA_HOST"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
import mongomock
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings

get_settings.cache_clear()
from app.main import app
from app.services import mongo_store

BASE = {"primary_property_type": "Office", "property_gfa_building": 150000, "year_built": 1970,
        "has_natural_gas": True, "has_steam": False, "has_electricity": True}
PROFILES = {
    "old_gas_office": BASE,
    "mid_hotel": {"primary_property_type": "Hotel", "property_gfa_building": 120000, "year_built": 1990,
                  "has_natural_gas": True, "has_steam": False, "has_electricity": True, "number_of_floors": 12},
    "all_electric_multifamily": {"primary_property_type": "Multifamily MR (5-9)", "property_gfa_building": 80000,
                                 "year_built": 2019, "has_natural_gas": False, "has_steam": False,
                                 "has_electricity": True},
    "steam_office_full": {**BASE, "has_steam": True, "year_built": 1958, "number_of_floors": 20,
                          "neighborhood": "DOWNTOWN", "building_type": "NonResidential",
                          "property_gfa_total": 150000, "property_gfa_parking": 0, "number_of_buildings": 1},
}

@pytest.fixture(scope="module")
def client():
    mongo_store.set_store(mongo_store.MongoStore(client=mongomock.MongoClient()))
    with TestClient(app) as c:
        yield c

def predict(client, payload):
    r = client.post("/api/v1/predict", json=payload)
    assert r.status_code == 200, r.text
    return r.json()

# /api/v1/predict
@pytest.mark.parametrize("name", list(PROFILES))
def test_predict_monotonic_in_building_area(client, name):
    grid = [20500, 30000, 50000, 75000, 100000, 150000, 220000, 300000, 450000, 600000]
    preds = [predict(client, {**PROFILES[name], "property_gfa_building": g})["predicted_total_ghg_mtco2e"] for g in grid]
    assert all(b >= a - 1e-9 for a, b in zip(preds, preds[1:])), f"{name}: {preds}"

def test_extreme_area_flags_out_of_distribution(client):
    r = predict(client, {**BASE, "property_gfa_building": 5_000_000})
    assert r["status"] == "ok"
    assert r["out_of_distribution"] is True
    assert any(d["field"].startswith("property_gfa_building") for d in r["ood_details"])
    normal = predict(client, BASE)
    assert normal["out_of_distribution"] is False

def test_campus_input_flags_out_of_distribution(client):
    r = predict(client, {**BASE, "number_of_buildings": 25})
    assert r["out_of_distribution"] is True

@pytest.mark.parametrize("drop", ["primary_property_type", "property_gfa_building", "year_built",
                                  "has_natural_gas", "has_steam", "has_electricity"])
def test_missing_required_field_returns_insufficient_info(client, drop):
    payload = {k: v for k, v in BASE.items() if k != drop}
    r = predict(client, payload)
    assert r["status"] == "insufficient_info"
    assert r["confidence"] == "low"
    assert r["missing_required_fields"] == [drop]
    assert r["predicted_total_ghg_mtco2e"] is None  # no default filled in, no estimate produced

def test_input_audit_and_leakage_guard(client):
    leaky = {**BASE, "SiteEnergyUse(kBtu)": 9e9, "site_eui": 300, "ENERGYSTARScore": 1}
    r, clean = predict(client, leaky), predict(client, BASE)
    assert set(r["input_audit"]["ignored_fields"]) == {"SiteEnergyUse(kBtu)", "site_eui", "ENERGYSTARScore"}
    assert r["predicted_total_ghg_mtco2e"] == clean["predicted_total_ghg_mtco2e"]
    assert set(r["input_audit"]["user_provided"]) == set(BASE)
    assert "number_of_floors" in r["input_audit"]["missing_optional"]
    for f in ("predicted_total_ghg_mtco2e", "estimated_ghgi_kgco2e_per_sf", "prediction_uncertainty_band_pct",
              "beps_covered", "building_size_tier", "is_all_electric", "out_of_distribution", "input_audit"):
        assert f in r
    assert r["estimated_ghgi_kgco2e_per_sf"] == pytest.approx(
        r["predicted_total_ghg_mtco2e"] * 1000 / BASE["property_gfa_building"], rel=1e-3)

def test_invalid_property_type(client):
    r = predict(client, {**BASE, "primary_property_type": "Spaceport"})
    assert r["status"] == "invalid_input"
    assert "Office" in r["allowed_values"]["primary_property_type"]

def test_size_tier_and_coverage(client):
    assert predict(client, {**BASE, "property_gfa_building": 250000})["building_size_tier"] == ">=220,001 SF"
    assert predict(client, {**BASE, "property_gfa_building": 35000})["building_size_tier"] == "30,001-50,000 SF"
    small = predict(client, {**BASE, "property_gfa_building": 15000})
    assert small["beps_covered"] is False and small["beps_assessment"]["compliance_status"] == "COMPLIANT"

def test_compliance_status_distribution_not_degenerate(client):
    """Across many profiles and input-completeness levels the rule layer must not collapse to NON_COMPLIANT."""
    types = ["Office", "Hotel", "K-12 School", "Multifamily Housing", "Retail Store", "Non-Refrigerated Warehouse",
             "Supermarket/Grocery Store", "Worship Facility", "Senior Living Community", "Other"]
    fuels = [(False, False), (True, False), (False, True), (True, True)]
    statuses = Counter()
    for t in types:
        for gas, steam in fuels:
            for yb, gfa in ((1955, 60000), (2005, 160000)):
                minimal = {"primary_property_type": t, "property_gfa_building": gfa, "year_built": yb,
                           "has_natural_gas": gas, "has_steam": steam, "has_electricity": True}
                full = {**minimal, "number_of_floors": 6, "number_of_buildings": 1, "property_gfa_total": gfa,
                        "property_gfa_parking": 0, "neighborhood": "EAST"}
                for payload in (minimal, full):
                    r = predict(client, payload)
                    statuses[r["beps_assessment"]["compliance_status"]] += 1
                    if not gas and not steam:  # all-electric -> exemption-eligible
                        assert r["beps_assessment"]["compliance_status"] == "COMPLIANT"
    total = sum(statuses.values())
    assert len(statuses) >= 2, statuses
    assert statuses["NON_COMPLIANT_ACTION_REQUIRED"] / total < 0.8, statuses
    assert statuses["COMPLIANT"] > 0, statuses

def test_borderline_band_flag(client):
    from app.services import beps_rules
    a = beps_rules.assess(0.85, "Office", 150000, False, False, 15.0)  # target 0.81 -> +4.9%
    assert a["compliance_status"] == "BORDERLINE_REVIEW" and "BORDERLINE_AUDIT_RECOMMENDED" in a["flags"]
    b = beps_rules.assess(1.5, "Office", 150000, False, False, 15.0)
    assert b["compliance_status"] == "NON_COMPLIANT_ACTION_REQUIRED"
    c = beps_rules.assess(0.3, "Office", 150000, False, False, 15.0)
    assert c["compliance_status"] == "COMPLIANT"

# Degraded mode (no LLM key)
def test_agent_degrades_gracefully_without_llm_key(client):
    r = client.post("/api/v1/agent", json={"message": "Assess this old gas-heated office building", "building_input": BASE})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "degraded"
    assert body["prediction_result"]["status"] == "ok"
    assert body["audit_id"] is None
    assert body["interaction_id"]  # interaction still logged
    r2 = client.post("/api/v1/agent", json={"message": "What is BEPS?"})
    assert r2.status_code == 200 and r2.json()["status"] == "degraded"
    hist = client.get("/api/v1/history").json()["items"]
    assert any(h["interaction_id"] == body["interaction_id"] for h in hist)
    rec = next(h for h in hist if h["interaction_id"] == body["interaction_id"])
    for k in ("user_message", "building_input", "prediction_result", "citations", "tool_trace", "agent_response"):
        assert k in rec

def test_qa_degrades_without_llm_key(client):
    r = client.post("/api/v1/qa", json={"question": "Which buildings does BEPS cover?"})
    assert r.status_code == 200 and r.json()["status"] == "degraded"

def test_health_reports_components(client):
    body = client.get("/health").json()
    assert body["checks"]["model_pipeline"]["ok"] and body["checks"]["ood_detector"]["ok"]
    assert body["checks"]["llm"]["configured"] is False
    assert body["status"] in ("ok", "degraded")

# Agent tools & graph routing
def test_predict_tool_calls_api_over_http(client):
    from app.agent import tools as T
    T.HTTP_TRANSPORT = httpx.ASGITransport(app=app)
    try:
        out = asyncio.run(T.predict_building_emissions.ainvoke({"building": BASE}))
    finally:
        T.HTTP_TRANSPORT = None
    assert out["status"] == "ok" and out["predicted_total_ghg_mtco2e"] > 0

def test_persist_tool_and_audit_endpoints(client):
    from app.agent import tools as T
    pred = predict(client, PROFILES["steam_office_full"])
    audit = {"building_input": PROFILES["steam_office_full"], "input_audit": pred["input_audit"],
             "prediction": {"predicted_total_ghg_mtco2e": pred["predicted_total_ghg_mtco2e"],
                            "estimated_ghgi_kgco2e_per_sf": pred["estimated_ghgi_kgco2e_per_sf"]},
             "beps_assessment": pred["beps_assessment"], "compliance_status": pred["beps_assessment"]["compliance_status"],
             "summary": "test", "citations": []}
    res = asyncio.run(T.persist_compliance_audit.ainvoke({"audit": audit}))
    assert res["audit_id"].startswith("AUD-")
    listed = client.get("/api/v1/audits", params={"status": res["compliance_status"]}).json()
    assert any(a["audit_id"] == res["audit_id"] for a in listed["items"])
    md = client.get(f"/api/v1/audits/{res['audit_id']}/export", params={"format": "md"})
    assert md.status_code == 200 and res["audit_id"] in md.text
    js = client.get(f"/api/v1/audits/{res['audit_id']}/export", params={"format": "json"})
    assert json.loads(js.text)["audit_id"] == res["audit_id"]

def test_graph_stops_on_insufficient_info_without_creating_audit(client, monkeypatch):
    """With a (faked) LLM the graph must route predict -> missing_info and never call persist."""
    from app.agent import graph as G
    from app.agent import tools as T
    from app.services import llm_client

    def fake_chat(self, messages, **kw):
        return json.dumps({"intent": "building_assessment",
                           "building": {"primary_property_type": "Office", "year_built": 1975, "has_natural_gas": True}})

    monkeypatch.setattr(llm_client.HostedLLMClient, "chat", fake_chat)
    T.HTTP_TRANSPORT = httpx.ASGITransport(app=app)
    before = mongo_store.get_store().audits.count_documents({})
    try:
        state = asyncio.run(G.build_graph().ainvoke({"message": "Assess my 1975 gas office", "building_input": {},
                                                     "tool_trace": []}))
    finally:
        T.HTTP_TRANSPORT = None
    assert state["status"] == "insufficient_info"
    assert set(state["missing_required"]) == {"property_gfa_building", "has_steam", "has_electricity"}
    assert [t["step"] for t in state["tool_trace"]] == ["understand", "predict_building_emissions"]
    assert mongo_store.get_store().audits.count_documents({}) == before

# LLM-planned tool loop (scenario_analysis)
FAKE_PASSAGES = [
    ("p-targets", "Office 2031-2035 GHGIT 0.81 kgCO2e/SF.", "BEPS-GHGI-Targets.pdf", 1),
    ("p-epa", "Stage 1 retrocommissioning precedes heating and cooling upgrades.", "EPA_BUM.pdf", 12),
]

class ScriptedPlanner:
    """Fake hosted LLM: `understand` returns a fixed intent, the planner replays scripted tool-call rounds."""

    def __init__(self, intent: dict, rounds: list[list[tuple[str, dict]]], final: str):
        self.intent, self.rounds, self.final = intent, rounds, final
        self.seen_tools: list[list[str]] = []   # tool names offered on each planner call
        self.tool_messages: list[dict] = []     # tool results the LLM had received at its latest call

    def chat(self, messages, **kw):
        return json.dumps(self.intent)

    def chat_with_tools(self, messages, tools, **kw):
        self.seen_tools.append([t["function"]["name"] for t in tools])
        self.tool_messages = [m for m in messages if m["role"] == "tool"]
        step = len(self.seen_tools) - 1
        if tools and step < len(self.rounds):
            calls = [{"id": f"c{step}_{i}", "name": n, "arguments": a} for i, (n, a) in enumerate(self.rounds[step])]
            return {"content": "", "tool_calls": calls,
                    "message": {"role": "assistant", "content": "", "tool_calls": [
                        {"id": c["id"], "type": "function",
                         "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}} for c in calls]}}
        return {"content": self.final, "tool_calls": [], "message": {"role": "assistant", "content": self.final}}

@pytest.fixture
def planner_env(client, monkeypatch):
    from app.agent import tools as T
    from app.services import llm_client, rag_engine

    def install(fake: ScriptedPlanner) -> ScriptedPlanner:
        monkeypatch.setattr(llm_client.HostedLLMClient, "chat", lambda self, m, **kw: fake.chat(m, **kw))
        monkeypatch.setattr(llm_client.HostedLLMClient, "chat_with_tools",
                            lambda self, m, tools, **kw: fake.chat_with_tools(m, tools, **kw))
        rows = [rag_engine.Passage(i, t, s, p, s, "text", 0.9) for i, t, s, p in FAKE_PASSAGES]
        monkeypatch.setattr(rag_engine.RagEngine, "retrieve", lambda self, q, k=None, sources=None, **kw:
                            [r for r in rows if not sources or r.source in sources])
        monkeypatch.setattr(rag_engine.RagEngine, "retrieve_multi", lambda self, q, k=None: (rows, [q]))
        return fake

    T.HTTP_TRANSPORT = httpx.ASGITransport(app=app)
    yield install
    T.HTTP_TRANSPORT = None

def run_graph(message, building_input=None):
    from app.agent import graph as G
    return asyncio.run(G.build_graph().ainvoke({"message": message, "building_input": building_input or {},
                                                "tool_trace": []}))

def test_planner_llm_chooses_tools_for_what_if(planner_env):
    """The LLM decides: two scenarios + two searches in one parallel round, then records only the as-is building."""
    electrify = {"has_natural_gas": False, "has_steam": False, "has_electricity": True}
    planner_env(ScriptedPlanner(
        intent={"intent": "scenario_analysis", "building": {}},
        rounds=[[("predict_building_emissions", {"scenario_label": "As-is"}),
                 ("predict_building_emissions", {"scenario_label": "Electrified", "overrides": electrify}),
                 ("search_beps_knowledge", {"query": "BEPS office GHGI target 2031", "scope": "regulation"}),
                 ("search_beps_knowledge", {"query": "EPA staged approach", "scope": "retrofit"})],
                [("persist_compliance_audit", {"scenario_label": "As-is", "rationale": "user asked for an assessment"})]],
        final="Electrification removes most emissions; target 0.81 [Source: BEPS-GHGI-Targets.pdf, p.1]. "
              "Start with retrocommissioning [Source: EPA_BUM.pdf, p.12]. Invented [Source: EPA_BUM.pdf, p.99]. "
              "Sloppy tag [Source: EPA_BUM.pdf, p.77 and model output]."))
    store = mongo_store.get_store()
    before = store.audits.count_documents({})
    state = run_graph("What if this gas office were fully electrified? Record the current building.", BASE)

    assert state["intent"] == "scenario_analysis" and state["status"] == "ok"
    assert [t["step"] for t in state["tool_trace"]] == [
        "understand", "plan", "predict_building_emissions", "predict_building_emissions", "search_beps_knowledge",
        "search_beps_knowledge", "plan", "persist_compliance_audit", "plan", "finalize"]
    sc = {s["label"]: s for s in state["scenario_summary"]}
    assert sc["As-is"]["changed_vs_baseline"] == [] and sc["As-is"]["building"] == BASE
    assert {c["field"] for c in sc["Electrified"]["changed_vs_baseline"]} == {"has_natural_gas"}
    assert sc["Electrified"]["compliance_status"] == "COMPLIANT"          # decided by the rule layer
    assert sc["As-is"]["estimated_ghgi_kgco2e_per_sf"] > sc["Electrified"]["estimated_ghgi_kgco2e_per_sf"]
    # exactly one audit, for the as-is scenario, carrying the final narrative and only verified citations
    assert store.audits.count_documents({}) == before + 1
    doc = store.get_audit(state["audit"]["audit_id"])
    assert doc["scenario_label"] == "As-is" and doc["origin"] == "agent_planner"
    assert doc["compliance_status"] == sc["As-is"]["compliance_status"]
    assert "retrocommissioning" in doc["summary"]
    assert {(c["source"], c["page"]) for c in doc["citations"]} == {("BEPS-GHGI-Targets.pdf", 1), ("EPA_BUM.pdf", 12)}
    assert "p.99" not in state["answer"] and "p.77" not in state["answer"]
    assert state["answer"].count("citation removed") == 2
    assert "| Electrified |" in state["answer"]                           # deterministic scenario table
    assert state["prediction"]["building_size_tier"]                      # dashboard gets the recorded scenario

def test_planner_refuses_audit_for_unestimated_scenario(planner_env):
    """Missing required fields reach the LLM as insufficient_info; audits for that scenario are rejected."""
    partial = {"primary_property_type": "Office", "year_built": 1975, "has_natural_gas": True}
    fake = planner_env(ScriptedPlanner(
        intent={"intent": "scenario_analysis", "building": partial},
        rounds=[[("predict_building_emissions", {"scenario_label": "As-is"})],
                [("persist_compliance_audit", {"scenario_label": "As-is", "rationale": "record"}),
                 ("persist_compliance_audit", {"scenario_label": "Ghost", "rationale": "record"})]],
        final="Please provide the floor area, district steam and electricity information."))
    before = mongo_store.get_store().audits.count_documents({})
    state = run_graph("Compare my 1975 gas office with an all-electric version")

    assert state["status"] == "insufficient_info"
    assert set(state["missing_required"]) == {"property_gfa_building", "has_steam", "has_electricity"}
    first_result = json.loads(fake.tool_messages[0]["content"])
    assert first_result["status"] == "insufficient_info" and "Do not guess" in first_result["instruction"]
    persists = [t for t in state["tool_trace"] if t["step"] == "persist_compliance_audit"]
    assert [t["status"] for t in persists] == ["rejected", "rejected"]
    assert mongo_store.get_store().audits.count_documents({}) == before
    assert state["audit"] == {}

def test_planner_cannot_rewrite_baseline_and_separate_building_is_labelled(planner_env):
    """The LLM cannot pass a full profile as a baseline variant (that is how guesses slip in); a second building
    described by the user is predicted as kind=separate_building and shown as such."""
    partial = {"primary_property_type": "Office", "year_built": 1975, "has_natural_gas": True}
    guessed = {**partial, "property_gfa_building": 100000, "has_steam": False, "has_electricity": True}
    other = PROFILES["all_electric_multifamily"]
    planner_env(ScriptedPlanner(
        intent={"intent": "scenario_analysis", "building": partial},
        rounds=[[("predict_building_emissions", {"scenario_label": "As-is", "building": guessed}),
                 ("predict_building_emissions", {"scenario_label": "Other", "kind": "separate_building",
                                                 "building": other})]],
        final="Need the floor area of your office."))
    state = run_graph("Compare my 1975 gas office with a 2019 all-electric multifamily of 80,000 SF")
    as_is = next(t for t in state["tool_trace"] if t["step"] == "predict_building_emissions")
    assert as_is["status"] == "rejected"
    sc = {s["label"]: s for s in state["scenario_summary"]}
    assert set(sc) == {"Other"} and sc["Other"]["kind"] == "separate_building"
    assert sc["Other"]["compliance_status"] == "COMPLIANT"
    assert "separate building" in state["answer"]

def test_planner_reports_missing_fields_when_llm_skips_prediction(planner_env):
    """If the LLM sees the input is incomplete and only searches policy, the response still lists what is missing."""
    planner_env(ScriptedPlanner(
        intent={"intent": "scenario_analysis", "building": {"primary_property_type": "Office", "year_built": 1975,
                                                             "has_natural_gas": True}},
        rounds=[[("search_beps_knowledge", {"query": "all-electric exemption", "scope": "regulation"})]],
        final="Please tell me the floor area and fuel connections."))
    state = run_graph("If I electrify my 1975 gas office, will it comply?")
    assert state["status"] == "insufficient_info" and state["audit"] == {}
    assert state["missing_required"] == ["property_gfa_building", "has_steam", "has_electricity"]
    assert "`property_gfa_building`" in state["answer"]

def test_planner_budget_and_invalid_arguments(planner_env, monkeypatch):
    """Bad arguments go back to the LLM as errors; at the round budget no tools are offered and it must answer."""
    monkeypatch.setattr(get_settings(), "agent_max_tool_rounds", 2)
    fake = planner_env(ScriptedPlanner(
        intent={"intent": "scenario_analysis", "building": {}},
        rounds=[[("predict_building_emissions", {"scenario_label": "A", "kind": "separate_building"}),  # no building
                 ("send_email", {"to": "x"})],                                    # not a tool
                [("search_beps_knowledge", {"query": "BEPS targets", "scope": "regulation"})],
                [("search_beps_knowledge", {"query": "never executed", "scope": "all"})]],
        final="Answer after budget."))
    state = run_graph("Rank three retrofit options for a hotel")

    assert [t["step"] for t in state["tool_trace"]].count("plan") == 3   # 2 tool rounds + 1 forced answer
    assert fake.seen_tools[-1] == []
    rejected = {t["step"] for t in state["tool_trace"] if t["status"] == "rejected"}
    assert rejected == {"predict_building_emissions", "send_email"}
    assert not any(t["input"].get("query") == "never executed" for t in state["tool_trace"] if t["type"] == "tool")
    assert "Answer after budget." in state["answer"]

def test_router_keeps_fixed_pipeline_for_single_assessment(planner_env):
    """A submitted form with a plain assessment request still takes the reproducible audit pipeline."""
    from app.agent import graph as G
    assert G.route_intent({"intent": "building_assessment"}) == "predict"
    assert G.route_intent({"intent": "scenario_analysis"}) == "agent_plan"
    assert G.route_intent({"intent": "policy_question"}) == "policy_search"
    planner_env(ScriptedPlanner(intent={"intent": "policy_question", "building": {}}, rounds=[], final=""))
    out = asyncio.run(G.understand({"message": "Assess this building", "building_input": BASE}))
    assert out["intent"] == "building_assessment"

def test_planner_tool_specs_are_closed_and_ref_free():
    from app.agent.tools import planner_tool_specs
    specs = {s["function"]["name"]: s["function"] for s in planner_tool_specs()}
    assert set(specs) == {"predict_building_emissions", "search_beps_knowledge", "persist_compliance_audit"}
    dumped = json.dumps(specs)
    assert "$ref" not in dumped and "anyOf" not in dumped
    props = specs["predict_building_emissions"]["parameters"]["properties"]
    for key in ("building", "overrides"):
        assert props[key]["additionalProperties"] is False and "has_steam" in props[key]["properties"]
    assert props["kind"]["enum"] == ["baseline_variant", "separate_building"]
