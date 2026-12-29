"""Tool-calling loop for open-ended requests (what-if analysis, comparisons, option ranking).

Nodes: agent_plan -> agent_act -> agent_plan ... -> agent_finalize.

- agent_plan: the LLM reads the conversation and the three tool schemas, then either requests tool calls
  (independent calls may come in one round) or writes the answer.
- agent_act: validates each call with Pydantic and runs it through the tools in agent/tools.py
  (predict endpoint over HTTP, RAG engine, MongoDB).
- agent_finalize: checks citations against the passages retrieved in this run, builds the scenario table
  and warnings, and attaches the final answer to any audit tickets.

Checks enforced in code:
- compliance status, GHGI and targets come from the predictor and the rule layer only;
- a baseline_variant scenario is the user's input plus explicit overrides, so the as-is scenario cannot contain
  values the LLM made up, and every override is shown to the user; insufficient_info is passed back unchanged;
- an audit ticket can only be stored for a scenario predicted successfully in this run, once per scenario;
- the number of tool rounds and scenarios is capped (agent_max_tool_rounds, agent_max_scenarios).
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import re
import time
from typing import Any

from pydantic import ValidationError

from app.agent import tools as T
from app.agent.reporting import TIMELINE_RULE, audit_document, prediction_warnings, to_passages, trace
from app.config import get_settings
from app.services.llm_client import HostedLLMClient
from app.services.mongo_store import get_store
from app.services.rag_engine import RagEngine

import beps_features as bf

PLANNER_PROMPT = """You are the planning core of a Seattle BEPS (Building Emissions Performance Standard) compliance
pre-assessment agent for property managers. Solve the user's request by calling tools, then write the answer.

How to work:
- Decide which scenarios the request needs (for example the as-is building plus each what-if variant, or each
  building being compared) and call predict_building_emissions once per scenario. Independent calls (several
  predictions, a regulation search and a retrofit search) should be issued in the SAME round.
- Call search_beps_knowledge for the regulatory facts (targets, deadlines, payments, exemptions, emissions
  factors) and for retrofit measures your answer relies on. Write focused English queries.
- Call persist_compliance_audit only when the user asks to assess a real building (record its as-is scenario)
  or explicitly asks for a record. Do not record hypothetical variants unless asked.
- You have at most {max_rounds} tool rounds and {max_scenarios} scenarios. Stop calling tools when you have
  what you need.

Data rules:
- BASELINE BUILDING below holds the only values the user gave for their building; the system supplies it to
  every kind='baseline_variant' scenario. The as-is scenario is a baseline_variant WITHOUT overrides. A what-if
  passes in `overrides` only the fields the what-if itself changes (e.g. electrification: has_natural_gas=false,
  has_steam=false, has_electricity=true). Never use overrides to fill in values the user did not give.
- Use kind='separate_building' only for another building the user describes in the message, with exactly the
  values stated there.
- Never invent values for the required fields ({required}). If the predictor reports missing_required_fields or
  invalid_fields, do not retry with guessed values: ask the user for them in your answer.
- Use the numbers returned by the tools exactly. Never recompute or change a compliance status.
- primary_property_type must be one of: {types}.

Answer rules:
- Every regulatory number, date, exemption, payment or retrofit step must end with the cite_as tag of the
  passage it came from, e.g. [Source: BEPS-GHGI-Targets.pdf, p.1]. Never cite anything you did not retrieve.
- {timeline_rule}
- Estimates come from a statistical model (uncertainty band in the tool output): call them a pre-assessment and
  name what an on-site audit by a Qualified Person should verify.
- The input list, a scenario table (labels, emissions, GHGI, targets, gaps, statuses) and the audit ticket IDs are
  shown to the user separately: do not reproduce them as a table or list. Explain what the numbers mean, compare
  the scenarios, and give a concrete, staged recommendation. Concise (<= 350 words).
- Always write the answer in English, even when the user writes in another language. Today is {today}."""

MALFORMED_CITATION_RE = re.compile(r"\[Source:\s*([^,\]]+?\.pdf)\s*,\s*p\.?\s*(\d+)[^\]\d][^\]]*\]", re.IGNORECASE)

BUDGET_NOTE = ("Tool budget reached. Do not request more tools: write the final answer now from the tool results "
               "above, following the answer rules.")

# Helpers
def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b or a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-9
    return a == b

def changed_fields(user_building: dict, scenario_building: dict) -> list[dict]:
    """Every contract field whose value in the scenario differs from what the user provided."""
    rows = []
    for f in bf.INPUT_FIELDS:
        u, s = user_building.get(f), scenario_building.get(f)
        if u is None and s is None:
            continue
        if not _same(u, s):
            rows.append({"field": f, "user": u, "scenario": s})
    return rows

def summarize_prediction(label: str, kind: str, pred: dict, changed: list[dict]) -> dict:
    """What the LLM sees from one prediction: compact, with the rule outcome and the timeline."""
    if pred.get("status") != "ok":
        return {"scenario_label": label, "kind": kind, "status": pred.get("status"),
                "missing_required_fields": pred.get("missing_required_fields") or [],
                "invalid_fields": pred.get("invalid_fields") or {}, "message": pred.get("message"),
                "instruction": "No estimate was produced. Do not guess values; ask the user for these fields."}
    a = pred["beps_assessment"]
    return {
        "scenario_label": label, "kind": kind, "status": "ok",
        "changed_vs_baseline": changed,
        "predicted_total_ghg_mtco2e": pred["predicted_total_ghg_mtco2e"],
        "prediction_range_mtco2e_p10_p90": pred.get("prediction_interval_mtco2e"),
        "estimated_ghgi_kgco2e_per_sf": pred["estimated_ghgi_kgco2e_per_sf"],
        "uncertainty_band_pct": pred["prediction_uncertainty_band_pct"],
        "beps_covered": pred["beps_covered"], "size_tier": pred["building_size_tier"],
        "is_all_electric": pred["is_all_electric"], "out_of_distribution": pred["out_of_distribution"],
        "ood_details": pred.get("ood_details") or [],
        **{k: a[k] for k in ("beps_activity_type", "target_ghgit_kgco2e_per_sf", "future_targets_kgco2e_per_sf",
                             "gap_to_target_pct", "compliance_status", "status_reason", "flags",
                             "verification_report_deadline", "first_target_deadline", "net_zero_interval")},
    }

def summarize_passage(row: dict) -> dict:
    pages = f"p.{row['page']}" + (f"-{row['page_end']}" if row.get("page_end") and row["page_end"] != row["page"] else "")
    return {"cite_as": f"[Source: {row['source']}, p.{row['page']}]", "pages": pages, "doc_title": row["doc_title"],
            "text": row["text"][:1400]}

def _call_key(name: str, args: dict) -> str:
    return name + ":" + json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)

def initial_messages(state: dict) -> list[dict]:
    s = get_settings()
    from app.services.inference import get_predictor

    system = PLANNER_PROMPT.format(max_rounds=s.agent_max_tool_rounds, max_scenarios=s.agent_max_scenarios,
                                   required=", ".join(bf.REQUIRED_FIELDS),
                                   types=", ".join(get_predictor().legal["primary_property_type"]),
                                   timeline_rule=TIMELINE_RULE.format(today=dt.date.today().isoformat()),
                                   today=dt.date.today().isoformat())
    user = (f"USER REQUEST:\n{state['message']}\n\nBASELINE BUILDING (values given by the user via form or text; "
            f"may be empty or incomplete):\n{json.dumps(state.get('building') or {}, ensure_ascii=False)}\n\n"
            "Your final answer must be written in English, whatever language the request is in.")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]

# Tool execution
class _Run:
    """Run-scoped view of the planner state while one round of tool calls executes."""

    def __init__(self, state: dict):
        self.state = state
        self.user_building = state.get("building") or {}
        self.scenarios: dict[str, dict] = dict(state.get("scenarios") or {})
        self.evidence: list[dict] = list(state.get("evidence") or [])
        self.audits: list[dict] = list(state.get("audits") or [])
        self.cache: dict[str, Any] = dict(state.get("call_cache") or {})

    async def predict(self, args: T.PredictScenarioArgs) -> tuple[dict, dict]:
        label = args.scenario_label.strip()
        if label not in self.scenarios and len(self.scenarios) >= get_settings().agent_max_scenarios:
            return {"error": f"scenario limit reached ({get_settings().agent_max_scenarios}); reuse existing scenarios"}, {}
        if args.kind == "separate_building":
            building, changed = args.building.model_dump(exclude_none=True), []
        else:  # the baseline always comes from the user's input, so the as-is scenario cannot carry guesses
            overrides = args.overrides.model_dump(exclude_none=True) if args.overrides else {}
            building = {**self.user_building, **overrides}
            changed = changed_fields(self.user_building, building)
        pred = await T.predict_building_emissions.ainvoke({"building": building})
        self.scenarios[label] = {"label": label, "kind": args.kind, "building": building, "prediction": pred,
                                 "changed": changed}
        a = pred.get("beps_assessment") or {}
        return summarize_prediction(label, args.kind, pred, changed), {
            "scenario": label, "kind": args.kind, "status": pred.get("status"),
            "ghgi": pred.get("estimated_ghgi_kgco2e_per_sf"),
            "compliance_status": a.get("compliance_status"), "changed": [c["field"] for c in changed],
            "missing_required_fields": pred.get("missing_required_fields") or []}

    async def search(self, args: T.SearchKnowledgeArgs) -> tuple[Any, dict]:
        rows = await T.search_beps_knowledge.ainvoke({"query": args.query, "scope": args.scope, "k": 4,
                                                      "decompose": args.scope == "all"})
        known = {r["id"] for r in self.evidence}
        self.evidence += [r for r in rows if r["id"] not in known]
        return [summarize_passage(r) for r in rows], {"passages": [f"{r['source']} p.{r['page']}" for r in rows]}

    async def persist(self, args: T.PersistAuditArgs) -> tuple[dict, dict]:
        label = args.scenario_label.strip()
        sc = self.scenarios.get(label)
        if sc is None:
            return {"error": f"unknown scenario '{label}'. Predict it first; known: {sorted(self.scenarios)}"}, {}
        if sc["prediction"].get("status") != "ok":
            return {"error": f"scenario '{label}' has no valid estimate ({sc['prediction'].get('status')}); "
                             "no audit can be created"}, {}
        done = next((a for a in self.audits if a["scenario_label"] == label), None)
        if done:
            return {**done, "note": "already recorded in this run"}, {"audit_id": done["audit_id"], "duplicate": True}
        doc = audit_document(building=sc["building"], message=self.state["message"], prediction=sc["prediction"],
                             summary=args.rationale, citations=[], origin="agent_planner", scenario_label=label)
        res = await T.persist_compliance_audit.ainvoke({"audit": doc})
        rec = {"audit_id": res["audit_id"], "compliance_status": res["compliance_status"], "scenario_label": label}
        self.audits.append(rec)
        return {**rec, "note": "status was set by the deterministic BEPS rules"}, rec

    async def execute(self, call: dict) -> tuple[dict, list[dict]]:
        """Run one tool call. Returns the tool message for the LLM and the trace record."""
        t0, name, args = time.time(), call["name"], call["arguments"]
        handler = {"predict_building_emissions": self.predict, "search_beps_knowledge": self.search,
                   "persist_compliance_audit": self.persist}.get(name)
        status = "ok"
        try:
            if handler is None:
                raise ValueError(f"unknown tool '{name}'; available: {sorted(T.PLANNER_TOOL_ARGS)}")
            if "__invalid_json__" in args:
                raise ValueError("arguments were not valid JSON")
            parsed = T.PLANNER_TOOL_ARGS[name].model_validate(args)
            key = _call_key(name, parsed.model_dump(exclude_none=True))
            if name != "persist_compliance_audit" and key in self.cache:
                result, out = self.cache[key], {"cached": True}
            else:
                result, out = await handler(parsed)
                if name != "persist_compliance_audit" and "error" not in result:
                    self.cache[key] = result
            if isinstance(result, dict) and "error" in result:
                status, out = "rejected", {"error": result["error"]}
        except ValidationError as exc:
            status = "rejected"
            result = {"error": "invalid arguments", "details": json.loads(exc.json(include_url=False))[:5]}
            out = {"error": "invalid arguments"}
        except ValueError as exc:
            status = "rejected"
            result = {"error": str(exc)}
            out = {"error": str(exc)}
        except Exception as exc:  # a failing backend is reported to the LLM, never raised
            status = "error"
            result = {"error": f"tool failed: {str(exc)[:200]}"}
            out = result
        msg = {"role": "tool", "tool_call_id": call["id"],
               "content": json.dumps(result, ensure_ascii=False, default=str)}
        return msg, trace(name, "tool", args, out, t0, status=status)

# Graph nodes
async def agent_plan(state: dict) -> dict:
    t0 = time.time()
    s = get_settings()
    msgs = list(state.get("messages") or initial_messages(state))
    rounds = state.get("rounds", 0)
    can_call = rounds < s.agent_max_tool_rounds
    request = msgs if can_call else msgs + [{"role": "user", "content": BUDGET_NOTE}]
    step = await asyncio.to_thread(HostedLLMClient().chat_with_tools, request,
                                   T.planner_tool_specs() if can_call else [], max_tokens=2400)
    calls = step["tool_calls"] if can_call else []
    msgs.append(step["message"] if calls else {"role": "assistant", "content": step["content"]})
    out = ({"round": rounds + 1, "tool_calls": [{"tool": c["name"], **({"scenario": c["arguments"].get("scenario_label")}
                                                                       if "scenario_label" in c["arguments"] else
                                                                       {"query": str(c["arguments"].get("query", ""))[:120]})}
                                                for c in calls]}
           if calls else {"round": rounds + 1, "decision": "answer", "budget_exhausted": not can_call})
    return {"messages": msgs, "pending_calls": calls, "answer": "" if calls else step["content"],
            "tool_trace": trace("plan", "llm", {"round": rounds + 1, "tools_offered": can_call}, out, t0)}

def after_plan(state: dict) -> str:
    return "agent_act" if state.get("pending_calls") else "agent_finalize"

async def agent_act(state: dict) -> dict:
    run = _Run(state)
    calls = state.get("pending_calls") or []
    # predictions and searches are independent -> run concurrently; audits need this round's predictions first
    first = [c for c in calls if c["name"] != "persist_compliance_audit"]
    later = [c for c in calls if c["name"] == "persist_compliance_audit"]
    results = list(await asyncio.gather(*(run.execute(c) for c in first)))
    for c in later:
        results.append(await run.execute(c))
    order = {c["id"]: i for i, c in enumerate(calls)}
    results.sort(key=lambda r: order.get(r[0]["tool_call_id"], 0))  # tool messages in the order they were asked
    tool_trace = [t for _, tr in results for t in tr]
    return {"messages": list(state["messages"]) + [m for m, _ in results], "pending_calls": [],
            "rounds": state.get("rounds", 0) + 1, "scenarios": run.scenarios, "evidence": run.evidence,
            "audits": run.audits, "call_cache": run.cache, "tool_trace": tool_trace}

def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return str(v)
    if float(v).is_integer():
        v = int(v)
    return f"{v:,}" if abs(v) >= 10000 else str(v)  # 185,000 SF but 1962, not 1,962

def scenario_table(scenarios: list[dict]) -> str:
    head = "| Scenario | Differs from the baseline input | Total MTCO2e/yr | GHGI | 2031-35 target | Gap | Status |"
    rows = [head, "|---|---|---:|---:|---:|---:|---|"]
    for sc in scenarios:
        p = sc["prediction"]
        if sc.get("kind") == "separate_building":
            changes = "separate building (as described in your message)"
        else:
            changes = ", ".join(f"`{c['field']}`: {_fmt(c['user'])} → {_fmt(c['scenario'])}" for c in sc["changed"]) or \
"none (baseline input)"
        if p.get("status") != "ok":
            missing = ", ".join(p.get("missing_required_fields") or list((p.get("invalid_fields") or {}).keys()))
            rows.append(f"| {sc['label']} | {changes} | — | — | — | — | "
                        f"not estimated, missing or invalid: {missing} |")
            continue
        a = p["beps_assessment"]
        gap = a.get("gap_to_target_pct")
        rows.append(f"| {sc['label']} | {changes} | {_fmt(p['predicted_total_ghg_mtco2e'])} | "
                    f"{p['estimated_ghgi_kgco2e_per_sf']} | {a['target_ghgit_kgco2e_per_sf']} | "
                    f"{'—' if gap is None else f'{gap:+}%'} | {a['compliance_status']} |")
    return "\n".join(rows)

async def agent_finalize(state: dict) -> dict:
    t0 = time.time()
    scenarios = list((state.get("scenarios") or {}).values())
    ok = [sc for sc in scenarios if sc["prediction"].get("status") == "ok"]
    audits = state.get("audits") or []

    raw = (state.get("answer") or "").strip() or "(The agent wrote no narrative; see the scenario results above.)"
    # tags with trailing words ("[Source: X.pdf, p.2 and model output]") would slip past validation: normalize them
    raw = MALFORMED_CITATION_RE.sub(lambda m: f"[Source: {m.group(1).strip()}, p.{m.group(2)}]", raw)
    passages = to_passages(state.get("evidence") or [])
    valid, bad = RagEngine.validate_citations(raw, passages)
    for h in bad:
        raw = re.sub(rf"\[Source:\s*{re.escape(h['source'])}\s*,\s*p\.?\s*{h['page']}\s*\]",
                     "[citation removed: not in retrieved evidence]", raw, flags=re.IGNORECASE)

    building = state.get("building") or {}
    provided = sorted(k for k in building if k in bf.INPUT_FIELDS)
    # required fields: missing in a scenario the predictor rejected, or - when the LLM (correctly) did not
    # attempt any prediction - missing from the baseline input
    missing = sorted({f for sc in scenarios for f in (sc["prediction"].get("missing_required_fields") or [])})
    if not scenarios:
        missing = [f for f in bf.REQUIRED_FIELDS if f not in building]
    status = "ok" if ok or not missing else "insufficient_info"

    transparency = ["**Inputs**",
                    "- Baseline input (from your form or message): "
                    + (", ".join(f"`{f}`" for f in provided) or "none")]
    if status == "insufficient_info":
        transparency.append("- Missing required fields (no defaults filled in, no audit created): "
                            + ", ".join(f"`{f}`" for f in missing))
    if scenarios:
        transparency.append("- Each scenario was built from your request; every field that differs from the baseline "
                            "input is listed below and nothing else was filled in.")
    parts: list[str] = ["\n".join(transparency)]
    warnings: list[str] = []
    if scenarios:
        parts.append("**Scenarios** (model estimate, status from the BEPS rules)\n\n" + scenario_table(scenarios))
    for sc in ok:
        warnings += prediction_warnings(sc["prediction"], label=sc["label"] if len(scenarios) > 1 else None)
    parts += warnings
    parts.append(raw)
    if audits:
        parts.append("**Audit tickets:** " + "; ".join(
            f"`{a['audit_id']}` ({a['scenario_label']}), **{a['compliance_status']}**" for a in audits))
    elif ok:
        parts.append("No audit ticket was stored for this request.")

    # attach the final narrative and the verified citations to every ticket created in this run
    updated = 0
    for a in audits:
        try:
            updated += get_store().update_audit(a["audit_id"], {"summary": raw, "citations": [
                {k: c[k] for k in ("source", "page", "doc_title")} for c in valid]})
        except Exception as exc:
            warnings.append(f"audit summary not updated: {str(exc)[:120]}")

    primary = next((state["scenarios"][a["scenario_label"]] for a in audits), ok[0] if ok else None)
    summary_rows = [{"label": sc["label"], "kind": sc.get("kind"), "changed_vs_baseline": sc["changed"],
                     "building": sc["building"], "status": sc["prediction"].get("status"),
                     **({k: sc["prediction"].get(k) for k in ("predicted_total_ghg_mtco2e", "estimated_ghgi_kgco2e_per_sf",
                                                               "prediction_uncertainty_band_pct", "out_of_distribution")}),
                     **{k: (sc["prediction"].get("beps_assessment") or {}).get(k)
                        for k in ("compliance_status", "target_ghgit_kgco2e_per_sf", "gap_to_target_pct")},
                     "missing_required_fields": sc["prediction"].get("missing_required_fields") or []}
                    for sc in scenarios]
    return {
        "answer": "\n\n".join(parts), "status": status, "citations": valid, "warnings": warnings,
        "prediction": primary["prediction"] if primary else None,
        "audit": audits[0] if audits else {}, "missing_required": missing if status == "insufficient_info" else [],
        "scenario_summary": summary_rows,
        "tool_trace": trace("finalize", "system", {"scenarios": len(scenarios)},
                            {"citations": len(valid), "hallucinated_removed": len(bad), "audits": [a["audit_id"] for a in audits],
                             "audits_updated": updated}, t0),
    }

__all__ = ["agent_plan", "agent_act", "agent_finalize", "after_plan", "changed_fields", "scenario_table"]
