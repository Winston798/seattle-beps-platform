"""Deterministic Seattle BEPS rules used by the predictor and the compliance workflow.

All values are transcribed from the official documents in data/docs:
  * GHGITs by Building Activity Type      -> BEPS-GHGI-Targets.pdf p.1 (2025 Director's Rule Table 4)
  * Emissions factors                     -> BEPS-GHGI-Targets.pdf p.2 (2025 Director's Rule Table 5)
  * Coverage (> 20,000 SF, excl. parking; industrial / manufacturing exempt) -> BEPS-Policy-Guide.pdf p.1
  * Compliance timeline by building size  -> BEPS-Policy-Guide.pdf p.1 (Figure 1)
  * All-electric exemption once verified  -> BEPS-Policy-Guide.pdf p.2-3
  * ACP available 2031-2035 only          -> BEPS-Policy-Guide.pdf p.3
"""
from __future__ import annotations

from dataclasses import dataclass

INTERVALS = ["2031-2035", "2036-2040", "2041-2045", "2046-2050"]

# Building Activity Type -> GHGIT (kgCO2e/SF/yr) per compliance interval
GHGIT: dict[str, tuple[float, float, float, float]] = {
    "College/University": (2.69, 1.57, 0.00, 0.00),
    "Data Center": (1.43, 0.83, 0.00, 0.00),
    "Entertainment/Public Assembly": (1.18, 0.69, 0.00, 0.00),
    "Fire/Police Station": (2.23, 1.30, 0.00, 0.00),
    "Hospital": (4.68, 2.73, 0.00, 0.00),
    "Hotel": (2.06, 1.20, 0.00, 0.00),
    "K-12 School": (0.95, 0.56, 0.00, 0.00),
    "Laboratory": (6.30, 3.68, 0.00, 0.00),
    "Medical Office": (2.11, 1.23, 0.00, 0.00),
    "Multifamily Housing": (0.89, 0.63, 0.37, 0.00),
    "Museum": (2.11, 1.23, 0.00, 0.00),
    "Non-Refrigerated Warehouse": (0.77, 0.45, 0.00, 0.00),
    "Office": (0.81, 0.47, 0.00, 0.00),
    "Other": (2.48, 1.45, 0.00, 0.00),
    "Recreation": (3.22, 1.88, 0.00, 0.00),
    "Refrigerated Warehouse": (0.98, 0.57, 0.00, 0.00),
    "Residence Hall/Dormitory": (1.16, 0.68, 0.00, 0.00),
    "Restaurant": (5.73, 3.34, 0.00, 0.00),
    "Retail Store": (1.03, 0.60, 0.00, 0.00),
    "Self-Storage Facility": (0.31, 0.18, 0.00, 0.00),
    "Senior Living Community": (2.11, 1.23, 0.00, 0.00),
    "Services": (1.36, 0.79, 0.00, 0.00),
    "Supermarket/Grocery Store": (3.42, 2.00, 0.00, 0.00),
    "Worship Facility": (1.20, 0.70, 0.00, 0.00),
}

# Model property type (ESPM / EPAPropertyType) -> BEPS Building Activity Type.
# The official translation table is Appendix A of the Director's Rule (not in the knowledge base); this is the
# direct name match, with the closest activity type for the remaining ESPM labels (flagged as approximate).
PROPERTY_TO_ACTIVITY: dict[str, tuple[str, bool]] = {
    "Office": ("Office", True),
    "Hotel": ("Hotel", True),
    "K-12 School": ("K-12 School", True),
    "Laboratory": ("Laboratory", True),
    "Medical Office": ("Medical Office", True),
    "Multifamily Housing": ("Multifamily Housing", True),
    "Multifamily LR (1-4)": ("Multifamily Housing", True),
    "Multifamily MR (5-9)": ("Multifamily Housing", True),
    "Non-Refrigerated Warehouse": ("Non-Refrigerated Warehouse", True),
    "Distribution Center": ("Non-Refrigerated Warehouse", False),
    "Retail Store": ("Retail Store", True),
    "Self-Storage Facility": ("Self-Storage Facility", True),
    "Senior Living Community": ("Senior Living Community", True),
    "Supermarket/Grocery Store": ("Supermarket/Grocery Store", True),
    "Worship Facility": ("Worship Facility", True),
    "Mixed Use Property": ("Other", False),
    "Other": ("Other", False),
}
MULTIFAMILY_TYPES = {k for k, (v, _) in PROPERTY_TO_ACTIVITY.items() if v == "Multifamily Housing"}

# Size tier -> (lower bound exclusive, upper inclusive, first verification/GHG report year, target years per interval)
SIZE_TIERS = [
    ("20,001-30,000 SF", 20_000, 30_000, 2030, (2035, 2040, 2045, 2050)),
    ("30,001-50,000 SF", 30_000, 50_000, 2029, (2034, 2039, 2044, 2049)),
    ("50,001-90,000 SF", 50_000, 90_000, 2028, (2033, 2038, 2043, 2048)),
    ("90,001-220,000 SF", 90_000, 220_000, 2027, (2032, 2037, 2042, 2047)),
    (">=220,001 SF", 220_000, float("inf"), 2027, (2031, 2036, 2041, 2046)),
]
EMISSION_FACTORS = {  # kgCO2e/kBtu: (baseline & 2027-2030, provisional 2031-2035)
    "Seattle City Light electricity": (0.0058, 0.0029),
    "Puget Sound Energy natural gas": (0.053, 0.053),
    "CenTrio district thermal energy": (0.081, 0.081),
}
COVERAGE_THRESHOLD_SF = 20_000
RULE_SOURCES = {
    "targets": "BEPS-GHGI-Targets.pdf p.1",
    "factors": "BEPS-GHGI-Targets.pdf p.2",
    "coverage_timeline": "BEPS-Policy-Guide.pdf p.1",
    "all_electric_exemption": "BEPS-Policy-Guide.pdf p.2-3",
    "acp": "BEPS-Policy-Guide.pdf p.3",
}


@dataclass
class TierInfo:
    tier: str
    verification_report_year: int
    target_years: tuple[int, int, int, int]


def size_tier(gfa_building: float) -> TierInfo | None:
    for name, lo, hi, rep, years in SIZE_TIERS:
        if lo < gfa_building <= hi:
            return TierInfo(name, rep, years)
    return None


def is_beps_covered(gfa_building: float) -> bool:
    # BEPS-Policy-Guide p.1: "larger than 20,000 square feet (SF), excluding parking"; the dataset's
    # PropertyGFABuildings already excludes parking. Industrial / manufacturing is exempt and not a model category.
    return gfa_building > COVERAGE_THRESHOLD_SF


def activity_type_for(primary_property_type: str) -> tuple[str, bool]:
    return PROPERTY_TO_ACTIVITY.get(primary_property_type, ("Other", False))


def compliance_schedule(gfa_building: float, activity: str) -> list[dict]:
    t = size_tier(gfa_building)
    if not t:
        return []
    targets = GHGIT[activity]
    sched = [{"interval": "2027-2030", "due": f"Oct. 1, {t.verification_report_year}",
              "obligation": "Benchmarking Verification + GHG Report (no GHGI target in this interval)",
              "ghgit_kgco2e_sf": None}]
    for interval, year, target in zip(INTERVALS, t.target_years, targets):
        sched.append({"interval": interval, "due": f"Oct. 1, {year}",
                      "obligation": "Meet GHGI target + Benchmarking Verification + GHG Report",
                      "ghgit_kgco2e_sf": target})
    return sched


def assess(ghgi: float, primary_property_type: str, gfa_building: float, is_all_electric: bool,
           out_of_distribution: bool, borderline_band_pct: float = 15.0) -> dict:
    """Deterministic pre-assessment against the FIRST GHGI target interval (2031-2035)."""
    activity, exact = activity_type_for(primary_property_type)
    target = GHGIT[activity][0]
    covered = is_beps_covered(gfa_building)
    tier = size_tier(gfa_building)
    gap_pct = (ghgi - target) / target * 100 if target > 0 else None
    within_band = gap_pct is not None and abs(gap_pct) <= borderline_band_pct
    flags: list[str] = []
    if within_band:
        flags.append("BORDERLINE_AUDIT_RECOMMENDED")
    if out_of_distribution:
        flags.append("OUT_OF_DISTRIBUTION_INPUT")
    if not exact:
        flags.append("APPROXIMATE_ACTIVITY_TYPE_MAPPING")
    if primary_property_type == "Mixed Use Property":
        flags.append("MIXED_USE_WEIGHTED_GHGIT_REQUIRED")

    if not covered:
        status, reason = "COMPLIANT", "Building GFA is not above 20,000 SF: not covered by BEPS."
    elif is_all_electric:
        status = "COMPLIANT"
        reason = ("All-electric building (no natural gas / district steam): eligible for the BEPS all-electric "
                  "exemption once a Qualified Person's Benchmarking Verification confirms no fossil-fuel use.")
    elif within_band:
        status = "BORDERLINE_REVIEW"
        reason = f"Estimated GHGI is within ±{borderline_band_pct:.0f}% of the 2031-2035 target."
    elif gap_pct is not None and gap_pct > borderline_band_pct:
        status = "NON_COMPLIANT_ACTION_REQUIRED"
        reason = f"Estimated GHGI exceeds the 2031-2035 target by {gap_pct:.0f}%."
    else:
        status = "COMPLIANT"
        reason = f"Estimated GHGI is {abs(gap_pct or 0):.0f}% below the 2031-2035 target."
    if out_of_distribution and status == "COMPLIANT" and covered and not is_all_electric:
        status = "BORDERLINE_REVIEW"
        reason += " Input is out of the training distribution, so the estimate needs on-site verification."

    return {
        "beps_activity_type": activity,
        "activity_mapping_exact": exact,
        "target_interval": "2031-2035",
        "target_ghgit_kgco2e_per_sf": target,
        "future_targets_kgco2e_per_sf": dict(zip(INTERVALS, GHGIT[activity])),
        "gap_to_target_pct": round(gap_pct, 1) if gap_pct is not None else None,
        "borderline_band_pct": borderline_band_pct,
        "compliance_status": status,
        "status_reason": reason,
        "flags": flags,
        "first_target_deadline": f"Oct. 1, {tier.target_years[0]}" if tier else None,
        "verification_report_deadline": f"Oct. 1, {tier.verification_report_year}" if tier else None,
        "schedule": compliance_schedule(gfa_building, activity) if covered else [],
        "net_zero_interval": "2046-2050" if activity == "Multifamily Housing" else "2041-2045",
        "rule_sources": RULE_SOURCES,
    }
