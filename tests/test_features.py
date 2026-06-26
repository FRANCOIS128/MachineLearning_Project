"""Unit tests for feature engineering and configuration."""

import numpy as np

from src.travel_mode import config
from src.travel_mode.data import categorize_mode, categorize_time


def test_categorize_mode_known_values():
    assert categorize_mode("Vehicle Driver") == "Car"
    assert categorize_mode("Train") == "Public Transport"
    assert categorize_mode("Walking") == "Walking"
    assert categorize_mode("Bicycle") == "Cycling"


def test_categorize_mode_handles_missing_and_unknown():
    assert categorize_mode(np.nan) == "Other"
    assert categorize_mode("Spaceship") == "Other"


def test_categorize_time_buckets():
    assert categorize_time(7) == "MorningPeak"
    assert categorize_time(17) == "EveningPeak"
    assert categorize_time(12) == "OffPeak"
    assert categorize_time(np.nan) == "OffPeak"


def test_feature_sets_are_nested():
    profile_num, profile_cat = config.feature_set("profile")
    pretrip_num, pretrip_cat = config.feature_set("pretrip")
    all_num, all_cat = config.feature_set("all")

    assert set(profile_num).issubset(pretrip_num)
    assert set(pretrip_num).issubset(all_num)
    assert set(profile_cat).issubset(pretrip_cat)


def test_pretrip_excludes_leakage_features():
    num, _ = config.feature_set("pretrip")
    for leak in config.OUTCOME_NUMERIC:
        assert leak not in num, f"{leak} leaks into the pretrip feature set"


def test_all_includes_leakage_features():
    num, _ = config.feature_set("all")
    for leak in config.OUTCOME_NUMERIC:
        assert leak in num
