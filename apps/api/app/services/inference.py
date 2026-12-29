"""Model loading, required-field guard, OOD detection and GHGI conversion."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.config import Settings, get_settings
from app.services import beps_rules

import beps_features as bf  # made importable by app.config

_lock = threading.Lock()
_singleton: "Predictor | None" = None

class Predictor:
    def __init__(self, artifacts_dir: str | Path):
        d = Path(artifacts_dir)
        self.pipeline = joblib.load(d / "model_pipeline.joblib")
        self.ood = joblib.load(d / "ood_detector.joblib")
        self.meta = json.loads((d / "model_metadata.json").read_text(encoding="utf-8"))
        self.legal = self.meta["feature_contract"]["legal_categories"]
        self.unc = self.meta["uncertainty"]

    # Input audit
    def _normalize(self, raw: dict[str, Any]) -> tuple[dict, dict, dict]:
        """Case-insensitive category matching + numeric sanity checks. Returns (values, invalid, normalized)."""
        values = dict(raw)
        invalid: dict[str, str] = {}
        normalized: dict[str, Any] = {}
        for f in bf.CATEGORICAL_FIELDS:
            v = values.get(f)
            if v is None or (isinstance(v, str) and not v.strip()):
                values[f] = None
                continue
            lookup = {c.lower(): c for c in self.legal[f]}
            key = str(v).strip().lower()
            if f == "neighborhood":
                key = " / ".join(p.strip() for p in key.split("/"))
            if key in lookup:
                if lookup[key] != v:
                    normalized[f] = lookup[key]
                values[f] = lookup[key]
            elif f == "primary_property_type":
                invalid[f] = f"'{v}' is not a supported primary_property_type"
            else:  # unknown optional category -> treated as missing, reported transparently
                normalized[f] = f"'{v}' not seen in training -> treated as unknown (missing)"
                values[f] = None
        gfa = values.get("property_gfa_building")
        if gfa is not None and gfa <= 0:
            invalid["property_gfa_building"] = "must be > 0"
        yb = values.get("year_built")
        if yb is not None and not (1800 <= yb <= 2030):
            invalid["year_built"] = "must be between 1800 and 2030"
        for f in ("number_of_buildings", "number_of_floors", "property_gfa_total", "property_gfa_parking"):
            if values.get(f) is not None and values[f] < 0:
                invalid[f] = "must be >= 0"
        if values.get("has_electricity") is False and not values.get("has_natural_gas") and not values.get("has_steam"):
            invalid["has_electricity"] = "a building must have at least one energy source"
        return values, invalid, normalized

    def _ood(self, v: dict) -> list[dict]:
        out = []
        for f, b in self.ood["bounds"].items():
            x = v.get(f)
            if x is None:
                continue
            if x < b["p01"] or x > b["p99"]:
                out.append({"field": f, "value": x,
                            "reason": f"outside training 1%-99% range [{b['p01']:,.0f}, {b['p99']:,.0f}]"})
        X = np.array([[np.log1p(v["property_gfa_building"]), v["year_built"]]])
        if self.ood["iforest"].predict(X)[0] == -1:
            out.append({"field": "property_gfa_building+year_built",
                        "value": [v["property_gfa_building"], v["year_built"]],
                        "reason": "IsolationForest flags this size/age combination as an outlier"})
        nb = v.get("number_of_buildings")
        if nb is not None and nb > 3:
            out.append({"field": "number_of_buildings", "value": nb,
                        "reason": "campus / portfolio (>3 buildings) is outside the single-building training scope"})
        return out

    # Predict
    def predict(self, payload: dict[str, Any], borderline_band_pct: float = 15.0) -> dict:
        known = {k: payload.get(k) for k in bf.INPUT_FIELDS}
        ignored = sorted(k for k in payload if k not in bf.INPUT_FIELDS)
        provided = [k for k in bf.INPUT_FIELDS if known.get(k) is not None and known.get(k) != ""]
        missing_req = [k for k in bf.REQUIRED_FIELDS if k not in provided]
        missing_opt = [k for k in bf.OPTIONAL_FIELDS if k not in provided]
        audit = {"user_provided": provided, "missing_optional": missing_opt, "missing_required": missing_req,
                 "ignored_fields": ignored, "normalized_values": {}}
        base = {"input_audit": audit, "model_version": self.meta.get("model_version")}
        if missing_req:
            return base | {
                "status": "insufficient_info", "confidence": "low", "missing_required_fields": missing_req,
                "message": "Required building fields are missing; no estimate is produced and no default is filled in."}

        values, invalid, normalized = self._normalize(known)
        audit["normalized_values"] = normalized
        if invalid:
            return base | {"status": "invalid_input", "confidence": "low", "invalid_fields": invalid,
                           "allowed_values": {"primary_property_type": self.legal["primary_property_type"]},
                           "message": "Some inputs are invalid; fix them and resubmit."}

        row = {k: values.get(k) for k in bf.INPUT_FIELDS}
        for b in bf.BOOLEAN_FIELDS:
            row[b] = int(bool(row[b]))
        pred = float(self.pipeline.predict(pd.DataFrame([row]))[0])
        pred = max(pred, 0.0)
        gfa = float(values["property_gfa_building"])
        ghgi = pred * 1000.0 / gfa
        is_all_electric = not values["has_natural_gas"] and not values["has_steam"]
        ood = self._ood(values)
        band = self.unc["per_type_band_pct"].get(values["primary_property_type"], self.unc["global_band_pct"])
        q = self.unc["signed_relative_error_quantiles"]
        interval = {"p10": round(pred / (1 + q["p90"]), 2), "p90": round(pred / (1 + q["p10"]), 2)}
        assessment = beps_rules.assess(ghgi, values["primary_property_type"], gfa, is_all_electric, bool(ood),
                                       borderline_band_pct)
        tier = beps_rules.size_tier(gfa)
        n_missing_opt = len(missing_opt)
        confidence = "low" if ood else ("medium" if n_missing_opt >= 3 or band > 60 else "high")
        return base | {
            "status": "ok", "confidence": confidence,
            "predicted_total_ghg_mtco2e": round(pred, 2),
            "estimated_ghgi_kgco2e_per_sf": round(ghgi, 4),
            "prediction_uncertainty_band_pct": band,
            "prediction_interval_mtco2e": interval,
            "beps_covered": beps_rules.is_beps_covered(gfa),
            "building_size_tier": tier.tier if tier else "<=20,000 SF (not covered)",
            "is_all_electric": is_all_electric,
            "out_of_distribution": bool(ood),
            "ood_details": ood,
            "compliance_flag": "BORDERLINE_AUDIT_RECOMMENDED" if "BORDERLINE_AUDIT_RECOMMENDED" in assessment["flags"] else None,
            "beps_assessment": assessment,
        }

def get_predictor(settings: Settings | None = None) -> Predictor:
    global _singleton
    with _lock:
        if _singleton is None:
            _singleton = Predictor((settings or get_settings()).artifacts_dir)
        return _singleton
