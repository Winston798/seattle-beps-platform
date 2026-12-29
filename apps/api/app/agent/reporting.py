"""Helpers shared by all agent routes: trace records, passage conversion, the audit document layout and the
warnings shown next to an estimate."""
from __future__ import annotations

import time
from typing import Any

from app.services.rag_engine import Passage

FIELD_DOC = {
    "primary_property_type": "primary property type",
    "property_gfa_building": "building gross floor area excluding parking (SF)",
    "year_built": "year built",
    "has_natural_gas": "uses natural gas",
    "has_steam": "connected to district steam",
    "has_electricity": "uses electricity",
    "building_type": "building type",
    "number_of_buildings": "number of buildings",
    "number_of_floors": "number of floors",
    "property_gfa_total": "total property GFA",
    "property_gfa_parking": "parking GFA",
    "neighborhood": "neighborhood",
}

# Used by both the audit pipeline prompt and the planner prompt.
TIMELINE_RULE = ("Timeline: describe only the schedule for this building's size tier as given in the tool / FACTS "
                 "output. Today is {today}; until the end of the 2027-2030 interval the obligation is Benchmarking "
                 "Verification + GHG Report only. GHGI targets first apply at first_target_deadline. Do not present "
                 "2031+ targets as penalties that apply today.")

AUDIT_PREDICTION_FIELDS = ("predicted_total_ghg_mtco2e", "estimated_ghgi_kgco2e_per_sf",
                           "prediction_uncertainty_band_pct", "prediction_interval_mtco2e", "beps_covered",
                           "building_size_tier", "is_all_electric", "out_of_distribution", "ood_details",
                           "confidence", "model_version")


def trace(step: str, kind: str, inp: Any, out: Any, t0: float, status: str = "ok") -> list[dict]:
    return [{"step": step, "type": kind, "input": inp, "output": out, "status": status,
             "duration_ms": int((time.time() - t0) * 1000)}]


def to_passages(rows: list[dict]) -> list[Passage]:
    return [Passage(r["id"], r["text"], r["source"], r["page"], r["doc_title"], r["chunk_type"], r["score"],
                    r.get("page_end")) for r in rows]


def audit_document(*, building: dict, message: str, prediction: dict, summary: str, citations: list[dict],
                   origin: str, scenario_label: str | None = None) -> dict:
    """Layout of a `compliance_audits` document. The status is copied from the rule evaluation."""
    a = prediction["beps_assessment"]
    doc = {
        "building_input": building,
        "user_message": message,
        "input_audit": prediction["input_audit"],
        "prediction": {k: prediction.get(k) for k in AUDIT_PREDICTION_FIELDS},
        "beps_assessment": a,
        "compliance_status": a["compliance_status"],
        "summary": summary,
        "citations": [{k: c.get(k) for k in ("source", "page", "doc_title")} for c in citations],
        "origin": origin,
    }
    if scenario_label:
        doc["scenario_label"] = scenario_label
    return doc


def prediction_warnings(pred: dict, label: str | None = None) -> list[str]:
    """Out-of-distribution, borderline, coverage and mixed-use notes for one successful prediction."""
    a = pred["beps_assessment"]
    tag = f"[{label}] " if label else ""
    out: list[str] = []
    if pred.get("out_of_distribution"):
        det = "; ".join(f"{d['field']}: {d['reason']}" for d in pred["ood_details"])
        out.append(f"**Warning:** {tag}input is outside the training data ({det}); "
                   "treat the estimate as indicative and verify on site.")
    if "BORDERLINE_AUDIT_RECOMMENDED" in a["flags"]:
        out.append(f"**Borderline:** {tag}estimated GHGI is {a['gap_to_target_pct']}% from the 2031-2035 target "
                   f"(within the ±{a['borderline_band_pct']:.0f}% band); an on-site audit by a Qualified Person "
                   "should settle the status.")
    if not pred.get("beps_covered"):
        out.append(f"**Note:** {tag}the building is not above 20,000 SF, so BEPS does not apply.")
    if "MIXED_USE_WEIGHTED_GHGIT_REQUIRED" in a["flags"]:
        out.append(f"**Note:** {tag}a mixed-use target must be weighted by the floor area of each use; "
                   "the 'Other' target is used as a proxy here.")
    return out
