"""FastAPI entry point: routes + lifespan hooks (model warm-up, auto-ingest when the vector store is empty)."""
from __future__ import annotations

import json
import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from app.config import get_settings
from app.schemas import AgentRequest, AgentResponse, BuildingInput, PredictResponse, QARequest, QAResponse
from app.services.inference import get_predictor
from app.services.llm_client import LLMUnavailable
from app.services.mongo_store import COMPLIANCE_STATUSES, get_store
from app.services.rag_engine import RagEngine, chroma_status, get_collection

log = logging.getLogger("beps.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
INGEST_STATE: dict = {"status": "not_started"}

def _auto_ingest() -> None:
    s = get_settings()
    if not s.llm_enabled:
        INGEST_STATE.update(status="skipped", reason="LLM_API_KEY not configured (embedding API unavailable)")
        log.warning("auto-ingest skipped: no LLM/embedding API key")
        return
    for attempt in range(10):  # chroma container may still be starting
        try:
            if get_collection(s).count() > 0:
                INGEST_STATE.update(status="ready", chunks=get_collection(s).count())
                log.info("vector store already populated (%s chunks)", INGEST_STATE["chunks"])
                return
            INGEST_STATE.update(status="running", started_at=time.time())
            from knowledge_base.ingest import run_ingest
            INGEST_STATE.update(run_ingest(log=log.info), status="ready")
            return
        except Exception as exc:
            INGEST_STATE.update(status="retrying", error=str(exc)[:200], attempt=attempt + 1)
            log.warning("auto-ingest attempt %s failed: %s", attempt + 1, exc)
            time.sleep(3)
    INGEST_STATE["status"] = "failed"

@asynccontextmanager
async def lifespan(app: FastAPI):
    get_predictor()  # fail fast if artifacts are missing
    s = get_settings()
    if s.auto_ingest:
        threading.Thread(target=_auto_ingest, daemon=True).start()
    log.info("API ready (llm_enabled=%s, chroma=%s)", s.llm_enabled, s.chroma_host or "embedded")
    yield

app = FastAPI(title="Seattle BEPS Carbon Pre-Assessment & Compliance Audit API", version="1.0.0",
              description="Pre-audit GHG estimation, BEPS knowledge QA with forced citations, and a LangGraph "
                          "compliance-audit agent. See README for the workflow.", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in get_settings().cors_origins.split(",")],
                   allow_methods=["*"], allow_headers=["*"])

# Health
@app.get("/health", tags=["system"])
def health():
    s = get_settings()
    checks = {"api": {"ok": True}}
    try:
        p = get_predictor()
        checks["model_pipeline"] = {"ok": True, "version": p.meta.get("model_version"),
                                    "test_r2_log": round(p.meta["test_metrics"]["R2_log"], 4)}
        checks["ood_detector"] = {"ok": True, "features": list(p.ood["bounds"].keys())}
    except Exception as exc:
        checks["model_pipeline"] = {"ok": False, "error": str(exc)[:200]}
        checks["ood_detector"] = {"ok": False}
    checks["mongodb"] = get_store().ping()
    checks["chromadb"] = chroma_status(s) | {"ingest": INGEST_STATE.get("status")}
    checks["llm"] = {"ok": s.llm_enabled, "configured": s.llm_enabled, "model": s.llm_model,
                     "embedding_model": s.embedding_model}
    core_ok = checks["model_pipeline"]["ok"] and checks["ood_detector"]["ok"]
    status = "ok" if all(c.get("ok") for c in checks.values()) else ("degraded" if core_ok else "error")
    return {"status": status, "checks": checks}

# Predict
@app.post("/api/v1/predict", response_model=PredictResponse, tags=["prediction"])
def predict(body: BuildingInput):
    payload = body.model_dump(exclude_none=False)
    payload.update(body.model_extra or {})
    return get_predictor().predict(payload, get_settings().borderline_band_pct)

@app.get("/api/v1/model", tags=["prediction"])
def model_card():
    m = get_predictor().meta
    return {k: m[k] for k in ("model_version", "feature_contract", "cv_metrics_final", "test_metrics", "uncertainty",
                              "deployed_family", "significance_test", "data")}

# QA
@app.post("/api/v1/qa", response_model=QAResponse, tags=["knowledge"])
def qa(body: QARequest):
    s = get_settings()
    if not s.llm_enabled:
        return QAResponse(status="degraded", answer="", message="LLM_API_KEY is not configured: knowledge QA is unavailable.")
    try:
        res = RagEngine(s).answer(body.question, k=body.k)
    except LLMUnavailable as exc:
        return QAResponse(status="degraded", answer="", message=f"LLM provider unavailable: {str(exc)[:200]}")
    return QAResponse(status="abstained" if res["abstained"] else "ok", answer=res["answer"], citations=res["citations"],
                      abstained=res["abstained"], partial=res["partial"],
                      hallucinated_citations_removed=len(res["hallucinated_citations"]),
                      search_queries=res["search_queries"], retrieved=res["retrieved"])

# Agent
@app.post("/api/v1/agent", response_model=AgentResponse, tags=["agent"])
async def agent(body: AgentRequest):
    from app.agent.graph import degraded_response, get_graph

    s = get_settings()
    building_input = body.building_input.model_dump(exclude_none=True) if body.building_input else None
    if body.building_input and body.building_input.model_extra:
        building_input.update(body.building_input.model_extra)
    result: dict
    if not s.llm_enabled:
        result = degraded_response(body.message, building_input, "LLM_API_KEY not configured")
    else:
        try:
            state = await get_graph().ainvoke({"message": body.message, "building_input": building_input or {},
                                               "tool_trace": []})
            pred = state.get("prediction")
            audit = state.get("audit") or {}
            result = {
                "status": state.get("status", "ok"), "intent": state.get("intent"),
                "agent_response": state.get("answer", ""), "building_input": state.get("building") or building_input,
                "prediction_result": pred,
                "compliance_status": audit.get("compliance_status"), "audit_id": audit.get("audit_id"),
                "audits": state.get("audits") or ([audit] if audit.get("audit_id") else []),
                "scenarios": state.get("scenario_summary", []),
                "citations": state.get("citations", []), "tool_trace": state.get("tool_trace", []),
                "warnings": state.get("warnings", []), "missing_required_fields": state.get("missing_required", []),
            }
        except LLMUnavailable as exc:
            result = degraded_response(body.message, building_input, f"LLM provider unavailable: {str(exc)[:160]}")
        except Exception as exc:
            log.exception("agent failure")
            result = {"status": "error", "agent_response": f"Agent error: {str(exc)[:200]}", "tool_trace": [],
                      "building_input": building_input}
    record = {"session_id": body.session_id, "user_message": body.message,
              "building_input": result.get("building_input"), "prediction_result": result.get("prediction_result"),
              "citations": result.get("citations", []), "tool_trace": result.get("tool_trace", []),
              "agent_response": result.get("agent_response"), "status": result.get("status"),
              "intent": result.get("intent"), "audit_id": result.get("audit_id"),
              "audits": result.get("audits", []), "scenarios": result.get("scenarios", [])}
    try:
        result["interaction_id"] = get_store().insert_interaction(json.loads(json.dumps(record, default=str)))
    except Exception as exc:
        log.warning("interaction persistence failed: %s", exc)
        result.setdefault("warnings", []).append(f"interaction log not persisted: {str(exc)[:120]}")
    return AgentResponse(**{k: v for k, v in result.items() if k in AgentResponse.model_fields})

# Audits & history
@app.get("/api/v1/audits", tags=["audits"])
def list_audits(status: str | None = Query(None, description="|".join(COMPLIANCE_STATUSES)),
                limit: int = Query(50, ge=1, le=500), skip: int = Query(0, ge=0)):
    if status and status not in COMPLIANCE_STATUSES:
        raise HTTPException(400, f"status must be one of {COMPLIANCE_STATUSES}")
    store = get_store()
    try:
        return {"items": store.list_audits(status, limit, skip), "counts": store.audit_status_counts()}
    except Exception as exc:
        raise HTTPException(503, f"MongoDB unavailable: {str(exc)[:150]}") from exc

@app.get("/api/v1/audits/{audit_id}", tags=["audits"])
def get_audit(audit_id: str):
    doc = get_store().get_audit(audit_id)
    if not doc:
        raise HTTPException(404, "audit not found")
    return doc

@app.get("/api/v1/audits/{audit_id}/export", tags=["audits"])
def export_audit(audit_id: str, format: str = Query("md", pattern="^(md|json)$")):
    doc = get_store().get_audit(audit_id)
    if not doc:
        raise HTTPException(404, "audit not found")
    headers = {"Content-Disposition": f'attachment; filename="{audit_id}.{format}"'}
    if format == "json":
        return PlainTextResponse(json.dumps(doc, indent=2, ensure_ascii=False, default=str),
                                 media_type="application/json", headers=headers)
    return PlainTextResponse(audit_to_markdown(doc), media_type="text/markdown", headers=headers)

def audit_to_markdown(d: dict) -> str:
    p, a, b = d.get("prediction", {}), d.get("beps_assessment", {}), d.get("building_input", {})
    rows = "\n".join(f"| {s['interval']} | {s['due']} | {s['obligation']} | {s['ghgit_kgco2e_sf'] if s['ghgit_kgco2e_sf'] is not None else '—'} |"
                     for s in a.get("schedule", []))
    cites = "\n".join(f"- {c['source']} p.{c['page']}" for c in d.get("citations", [])) or "- (none)"
    ia = d.get("input_audit", {})
    return f"""# BEPS Compliance Pre-Assessment: {d['audit_id']}

- Created: {d.get('created_at')}
- **Compliance status: {d.get('compliance_status')}**. {a.get('status_reason', '')}
- Flags: {', '.join(a.get('flags', [])) or 'none'}

## Building profile
{chr(10).join(f'- `{k}`: {v}' for k, v in b.items())}

- User-provided fields: {', '.join(ia.get('user_provided', []))}
- Optional fields left empty: {', '.join(ia.get('missing_optional', [])) or 'none'}

## Model estimate (pre-audit)
- Total GHG: **{p.get('predicted_total_ghg_mtco2e')} MTCO2e/yr** (p10-p90: {p.get('prediction_interval_mtco2e')})
- GHGI: **{p.get('estimated_ghgi_kgco2e_per_sf')} kgCO2e/SF/yr** (±{p.get('prediction_uncertainty_band_pct')}%)
- Size tier: {p.get('building_size_tier')}; BEPS covered: {p.get('beps_covered')}; All-electric: {p.get('is_all_electric')}
- Out of distribution: {p.get('out_of_distribution')}

## BEPS target ({a.get('beps_activity_type')})
- 2031-2035 GHGIT: {a.get('target_ghgit_kgco2e_per_sf')} kgCO2e/SF/yr; gap: {a.get('gap_to_target_pct')}%
- Net-zero interval: {a.get('net_zero_interval')}

| Interval | Due | Obligation | GHGIT (kgCO2e/SF/yr) |
|---|---|---|---|
{rows}

## Assessment narrative
{d.get('summary', '')}

## Citations
{cites}

_Model-based pre-assessment; it does not replace Benchmarking Verification by a Qualified Person._
"""

@app.get("/api/v1/history", tags=["audits"])
def history(limit: int = Query(50, ge=1, le=500), skip: int = Query(0, ge=0)):
    try:
        return {"items": get_store().list_interactions(limit, skip)}
    except Exception as exc:
        raise HTTPException(503, f"MongoDB unavailable: {str(exc)[:150]}") from exc
