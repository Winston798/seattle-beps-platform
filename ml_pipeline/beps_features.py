"""Shared feature contract for the Seattle BEPS emissions model.

This module is imported both by the training notebook and by the FastAPI inference
service (it is copied next to the API package inside the Docker image), so the
pickled pipeline can be un-pickled in either place.

Leakage rule: only fields that a property manager can supply BEFORE an energy audit
are allowed here. No metered energy, EUI, ENERGY STAR score or GHG intensity column
may ever enter the model input.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Contract (API field names == model input names)
REQUIRED_FIELDS = [
    "primary_property_type",
    "property_gfa_building",
    "year_built",
    "has_natural_gas",
    "has_steam",
    "has_electricity",
]
OPTIONAL_FIELDS = [
    "building_type",
    "number_of_buildings",
    "number_of_floors",
    "property_gfa_total",
    "property_gfa_parking",
    "neighborhood",
]
INPUT_FIELDS = REQUIRED_FIELDS + OPTIONAL_FIELDS

CATEGORICAL_FIELDS = ["primary_property_type", "building_type", "neighborhood"]
BOOLEAN_FIELDS = ["has_natural_gas", "has_steam", "has_electricity"]
NUMERIC_FIELDS = [
    "property_gfa_building",
    "year_built",
    "number_of_buildings",
    "number_of_floors",
    "property_gfa_total",
    "property_gfa_parking",
]
ENGINEERED_FEATURES = [
    "building_age",
    "parking_ratio",
    "floor_area_per_floor",
    "is_all_electric",
    "log_gfa_building",
]

# Columns that must never be model inputs (target leakage: emissions = energy x factor)
FORBIDDEN_COLUMNS = [
    "SiteEnergyUse(kBtu)", "SiteEnergyUseWN(kBtu)", "Electricity(kBtu)", "Electricity(kWh)",
    "NaturalGas(kBtu)", "NaturalGas(therms)", "SteamUse(kBtu)", "SiteEUI(kBtu/sf)",
    "SiteEUIWN(kBtu/sf)", "SourceEUI(kBtu/sf)", "SourceEUIWN(kBtu/sf)",
    "GHGEmissionsIntensity", "ENERGYSTARScore", "TotalGHGEmissions",
]

# Reference year used to compute building age (fixed so that inference is reproducible)
REFERENCE_YEAR = 2025

# Monotone direction of each model feature w.r.t. property_gfa_building
# (+1: grows with GFA, -1: shrinks with GFA). Used to build LightGBM monotone constraints
# so that predicted total emissions never decrease when only the building GFA increases.
GFA_MONOTONE_DIRECTION = {
    "property_gfa_building": 1,
    "log_gfa_building": 1,
    "floor_area_per_floor": 1,
    "parking_ratio": -1,
}

def _to_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.astype(float)
    mapping = {"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0, "yes": 1.0, "no": 0.0}
    return series.map(lambda v: mapping.get(str(v).strip().lower(), np.nan)
                      if v is not None and not (isinstance(v, float) and np.isnan(v)) else np.nan)

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive engineered features from the raw contract fields (NaN-preserving)."""
    out = df.copy()
    gfa = out["property_gfa_building"].astype(float)
    parking = out["property_gfa_parking"].astype(float)
    floors = out["number_of_floors"].astype(float)
    out["building_age"] = REFERENCE_YEAR - out["year_built"].astype(float)
    # Parking share of the whole property; NaN when parking not provided (no silent default)
    out["parking_ratio"] = parking / (gfa + parking)
    out["floor_area_per_floor"] = gfa / floors.where(floors > 0)
    out["is_all_electric"] = ((out["has_natural_gas"] == 0) & (out["has_steam"] == 0)).astype(float)
    out["log_gfa_building"] = np.log1p(gfa)
    return out

class BepsFeatureBuilder(BaseEstimator, TransformerMixin):
    """Turns raw contract fields into the model matrix.

    * numeric/boolean fields -> float (NaN kept for missing optional fields)
    * categorical fields -> pandas ``category`` with the categories learnt at fit time;
      unseen / missing -> NaN (LightGBM handles it natively)
    * optional engineered features (subset selected by ``engineered``)
    """

    def __init__(self, engineered: tuple | list | None = None, drop: tuple | list | None = None):
        self.engineered = engineered
        self.drop = drop

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X).copy()
        for c in INPUT_FIELDS:
            if c not in X.columns:
                X[c] = np.nan
        for c in BOOLEAN_FIELDS:
            X[c] = _to_bool(X[c])
        for c in NUMERIC_FIELDS:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        for c in CATEGORICAL_FIELDS:
            X[c] = X[c].astype(object).where(X[c].notna(), None)
        return X

    def fit(self, X, y=None):
        X = self._prepare(X)
        self.categories_ = {
            c: sorted(str(v) for v in X[c].dropna().unique()) for c in CATEGORICAL_FIELDS
        }
        self.feature_names_out_ = self._feature_list()
        return self

    def _feature_list(self) -> list[str]:
        eng = list(self.engineered) if self.engineered is not None else []
        feats = INPUT_FIELDS + [e for e in ENGINEERED_FEATURES if e in eng]
        drop = set(self.drop or [])
        return [f for f in feats if f not in drop]

    def transform(self, X):
        X = self._prepare(X)
        X = add_engineered_features(X)
        for c in CATEGORICAL_FIELDS:
            X[c] = pd.Categorical(X[c].map(lambda v: str(v) if v is not None else None),
                                  categories=self.categories_[c])
        return X[self.feature_names_out_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_, dtype=object)

class DenseEncoder(BaseEstimator, TransformerMixin):
    """One-hot + median-impute + missing-indicator + scaling for models that cannot
    consume NaN / categoricals natively (Ridge, MLP, RandomForest baseline).

    Missingness is made explicit through indicator columns, never hidden."""

    def __init__(self, scale: bool = True):
        self.scale = scale

    @staticmethod
    def _numeric(X: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        num = X[cols].astype(float).copy()
        for c in cols:  # heavy-tailed area columns -> log scale for linear / NN models
            if ("gfa" in c or "floor_area" in c) and not c.startswith("log_"):
                num[c] = np.log1p(num[c].clip(lower=0))
        return num

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X)
        self.cat_cols_ = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        self.num_cols_ = [c for c in X.columns if c not in self.cat_cols_]
        self.levels_ = {c: list(X[c].cat.categories) for c in self.cat_cols_}
        num = self._numeric(X, self.num_cols_)
        self.medians_ = num.median()
        self.miss_cols_ = [c for c in self.num_cols_ if num[c].isna().any()]
        # winsorise to the training 1%-99% range so linear / NN models cannot extrapolate wildly
        self.lo_, self.hi_ = num.quantile(0.01), num.quantile(0.99)
        filled = num.clip(self.lo_, self.hi_, axis=1).fillna(self.medians_)
        self.mean_ = filled.mean()
        self.std_ = filled.std().replace(0, 1.0)
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        num = self._numeric(X, self.num_cols_)
        filled = num.clip(self.lo_, self.hi_, axis=1).fillna(self.medians_)
        parts = [((filled - self.mean_) / self.std_) if self.scale else filled]
        parts.append(num[self.miss_cols_].isna().astype(float).add_suffix("__missing"))
        for c in self.cat_cols_:
            codes = pd.get_dummies(X[c].astype(pd.CategoricalDtype(self.levels_[c])),
                                   prefix=c, dummy_na=True, dtype=float)
            parts.append(codes)
        return pd.concat(parts, axis=1).values

def monotone_constraints_for(feature_names: list[str]) -> list[int]:
    return [GFA_MONOTONE_DIRECTION.get(f, 0) for f in feature_names]
