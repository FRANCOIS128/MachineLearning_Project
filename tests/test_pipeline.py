"""Integration tests for data loading and the preprocessing pipeline."""

import numpy as np
import pytest

from src.travel_mode import config, data
from src.travel_mode.preprocessing import build_preprocessor

pytestmark = pytest.mark.skipif(
    not config.CLEAN_DATA_PATH.exists(),
    reason="clean_full_data.csv not present; run data prep first.",
)


def test_load_dataset_shapes_align():
    X, y, num, cat = data.load_dataset("pretrip")
    assert len(X) == len(y)
    assert len(X) > 0
    assert set(num + cat) == set(X.columns)


def test_target_only_contains_known_classes():
    _, y, _, _ = data.load_dataset("profile")
    assert set(y.unique()).issubset(set(config.TARGET_CLASSES))


def test_preprocessor_transforms_without_nan():
    X, _, num, cat = data.load_dataset("pretrip")
    pre = build_preprocessor(num, cat)
    Xt = pre.fit_transform(X)
    assert Xt.shape[0] == len(X)
    assert not np.isnan(Xt).any(), "Preprocessed matrix should contain no NaNs"
