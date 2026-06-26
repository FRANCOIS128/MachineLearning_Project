"""Data loading, merging and feature engineering.

Two entry points:
- ``build_from_raw``  : reproduce the clean table from the three raw VISTA CSVs.
- ``load_dataset``    : convenience loader that returns (X, y) for a feature set,
                        using the cached clean table when available.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


# --------------------------------------------------------------------------- #
# Feature engineering helpers
# --------------------------------------------------------------------------- #
def categorize_mode(mode: object) -> str:
    """Map a raw ``linkmode`` value to one of the modelled travel modes."""
    if pd.isna(mode):
        return "Other"
    mode = str(mode).lower()
    if "vehicle" in mode or "car" in mode:
        return "Car"
    if any(x in mode for x in ["train", "tram", "bus", "public"]):
        return "Public Transport"
    if "walk" in mode or "pedestrian" in mode:
        return "Walking"
    if "bicycle" in mode or "bike" in mode or "cycling" in mode:
        return "Cycling"
    return "Other"


def categorize_time(hour: object) -> str:
    """Bucket a departure hour into a coarse time-of-day period."""
    if pd.isna(hour):
        return "OffPeak"
    if 6 <= hour <= 9:
        return "MorningPeak"
    if 16 <= hour <= 19:
        return "EveningPeak"
    return "OffPeak"


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


# --------------------------------------------------------------------------- #
# Builders / loaders
# --------------------------------------------------------------------------- #
def build_from_raw() -> pd.DataFrame:
    """Merge the raw household/person/trip tables and engineer features."""
    households = pd.read_csv(
        config.DATASETS_DIR / "household_vista_2023_2024.csv",
        dtype={"hhid": "string"},
    )
    persons = pd.read_csv(
        config.DATASETS_DIR / "person_vista_2023_2024.csv",
        dtype={"hhid": "string", "persid": "string"},
    )
    trips = pd.read_csv(
        config.DATASETS_DIR / "trips_vista_2023_2024.csv",
        dtype={"hhid": "string", "persid": "string", "tripid": "string"},
    )

    households = _clean_columns(households)
    persons = _clean_columns(persons)
    trips = _clean_columns(trips)

    persons_households = persons.merge(households, on="hhid", how="left")
    full = trips.merge(persons_households, on=["persid", "hhid"], how="left")

    full[config.TARGET] = full["linkmode"].apply(categorize_mode)
    full = full[full[config.TARGET].isin(config.TARGET_CLASSES)].copy()

    if {"hhsize", "totalvehs"}.issubset(full.columns):
        full["veh_per_capita"] = full["totalvehs"] / full["hhsize"].replace(0, 1)
    if "starthour" in full.columns:
        full["time_period"] = full["starthour"].apply(categorize_time)

    return full


def load_clean_table(rebuild: bool = False) -> pd.DataFrame:
    """Return the clean merged table, rebuilding from raw if requested/missing."""
    if rebuild or not config.CLEAN_DATA_PATH.exists():
        return build_from_raw()
    return pd.read_csv(config.CLEAN_DATA_PATH)


def load_dataset(
    feature_set_name: str = "pretrip", rebuild: bool = False
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Load features ``X`` and target ``y`` for a named feature set.

    Returns
    -------
    X : DataFrame of selected raw (un-encoded) features.
    y : Series of travel-mode labels.
    numeric_cols, categorical_cols : the columns actually present in ``X``.
    """
    df = load_clean_table(rebuild=rebuild)
    numeric, categorical = config.feature_set(feature_set_name)

    numeric = [c for c in numeric if c in df.columns]
    categorical = [c for c in categorical if c in df.columns]

    df = df[df[config.TARGET].isin(config.TARGET_CLASSES)].copy()

    X = df[numeric + categorical].copy()
    for col in numeric:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in categorical:
        # Clean object dtype with np.nan for missing (avoids pandas NA issues
        # inside scikit-learn's imputers).
        X[col] = X[col].map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)

    y = df[config.TARGET].astype(str)
    return X, y, numeric, categorical
