"""Central configuration: paths, feature groups, model definitions.

The most important idea in this project lives here: features are grouped by
*when the information becomes available*, so we can separate genuine
prediction from target leakage.

- PROFILE  : who the traveller is (household + demographics). Known long
             before any trip is taken.
- CONTEXT  : legacy trip context. The diary sequence and routed distance
             may be unavailable before departure. V2 excludes both.
- OUTCOME  : quantities that are only realised *because of* the chosen mode
             (actual trip duration / travel time). These are leakage for a
             mode-choice model: a 40-minute, 2 km trip is "obviously" walking.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[2]

DATASETS_DIR = ROOT / "datasets"
PREPROCESSED_DIR = ROOT / "preprocessed_data"
CLEAN_DATA_PATH = PREPROCESSED_DIR / "clean_full_data.csv"

# Keep legacy commands intact while allowing an isolated v1 reproduction.
ARTIFACTS_DIR = Path(os.getenv("VISTA_V1_ARTIFACTS") or ROOT / "artifacts")
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# --------------------------------------------------------------------------- #
# Target
# --------------------------------------------------------------------------- #
TARGET = "travel_mode"
TARGET_CLASSES = ["Car", "Cycling", "Public Transport", "Walking"]

# --------------------------------------------------------------------------- #
# Feature groups (numeric / categorical split inside each group)
# --------------------------------------------------------------------------- #
PROFILE_NUMERIC = ["hhsize", "totalvehs", "veh_per_capita"]
PROFILE_CATEGORICAL = [
    "hhinc_group",
    "dwelltype",
    "owndwell",
    "sex",
    "agegroup",
    "relationship",
    "carlicence",
    "anywork",
]

CONTEXT_NUMERIC = ["cumdist", "tripno"]
CONTEXT_CATEGORICAL = ["time_period", "origpurp1", "destpurp1"]

# Leakage features: only knowable *after* the mode is chosen.
OUTCOME_NUMERIC = ["triptime", "travtime"]
OUTCOME_CATEGORICAL: list[str] = []


def feature_set(name: str) -> tuple[list[str], list[str]]:
    """Return (numeric_features, categorical_features) for a named feature set.

    Parameters
    ----------
    name : {"profile", "pretrip", "all"}
        - profile : household + demographics only.
        - pretrip : profile + historical trip context, including uncertain
                    distance and trip sequence fields.
        - all     : pretrip + mode-dependent trip outcomes (leakage; inflates
                    accuracy and is used as a cautionary baseline).
    """
    name = name.lower()
    if name == "profile":
        numeric = PROFILE_NUMERIC
        categorical = PROFILE_CATEGORICAL
    elif name == "pretrip":
        numeric = PROFILE_NUMERIC + CONTEXT_NUMERIC
        categorical = PROFILE_CATEGORICAL + CONTEXT_CATEGORICAL
    elif name == "all":
        numeric = PROFILE_NUMERIC + CONTEXT_NUMERIC + OUTCOME_NUMERIC
        categorical = PROFILE_CATEGORICAL + CONTEXT_CATEGORICAL + OUTCOME_CATEGORICAL
    else:
        raise ValueError(
            f"Unknown feature set '{name}'. Choose from: profile, pretrip, all."
        )
    return list(numeric), list(categorical)


FEATURE_SETS = ["profile", "pretrip", "all"]
