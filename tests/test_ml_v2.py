"""Selection, household isolation and prediction tests with synthetic travel diaries."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupShuffleSplit

from src.travel_mode import train
from src.vista import ml


@pytest.fixture
def trips():
    rows = []
    for h in range(20):
        for i, mode in enumerate(ml.LABELS):
            rows.append(
                {
                    **{name: "Example" for name in ml.CATEGORICAL},
                    "batch_id": "fixture",
                    "build_id": "revision",
                    "hhid": f"h{h}",
                    "persid": f"p{h}",
                    "tripid": f"t{h}-{i}",
                    "travel_mode": mode,
                    "hhsize": 2,
                    "totalvehs": h % 3,
                    "veh_per_capita": (h % 3) / 2,
                    "tripno": i + 1,
                    "cumdist": None if h == 0 else 0.2 + i,
                    "origpurp1": ["Home", "Work", "School", "Shopping"][i],
                    "triptime": i,
                    "travtime": i,
                    "stop_count": i,
                    "trippoststratweight": 10,
                }
            )
    return pd.DataFrame(rows)


def test_v1_persistence_and_exports_ignore_test_ranking(tmp_path, monkeypatch):
    # Deliberately give the less accurate constant classifier the better training CV.
    X = pd.DataFrame({"example": range(100)})
    y = pd.Series(["Car"] * 52 + ml.LABELS[1:] * 16)
    models = {
        "Favorite on test": DummyClassifier(strategy="most_frequent"),
        "Favorite on CV": DummyClassifier(strategy="constant", constant=1),
    }
    monkeypatch.setattr(train.data, "load_dataset", lambda *a, **k: (X, y, ["example"], []))
    monkeypatch.setattr(train.modeling, "get_models", lambda **kw: models)
    cv_scores = iter([(0.1, 0), (0.5, 0)])
    monkeypatch.setattr(train, "cross_val_macro_f1", lambda *a: next(cv_scores))
    for func in ("model_comparison", "feature_set_comparison", "confusion_matrix", "per_class_f1"):
        monkeypatch.setattr(train.evaluate, f"plot_{func}", lambda *a: None)
    for directory in ("MODELS_DIR", "METRICS_DIR", "FIGURES_DIR", "ARTIFACTS_DIR"):
        monkeypatch.setattr(train.config, directory, tmp_path)
    monkeypatch.setattr(train.config, "FEATURE_SETS", ["pretrip"])
    monkeypatch.setattr(sys, "argv", ["train", "--experiment"])
    train.main()
    summary = pd.read_csv(tmp_path / "summary_all.csv")
    assert summary.macro_f1.iloc[0] < summary.macro_f1.iloc[1]
    assert summary.selected_by_cv.tolist() == [True, False]
    assert summary.model.iloc[0] == "Favorite on CV"
    assert (
        train.joblib.load(tmp_path / "best_model_pretrip.joblib")["model_name"] == "Favorite on CV"
    )
    assert json.loads((tmp_path / "headline.json").read_text())[0]["model"] == "Favorite on CV"
    assert pd.read_csv(tmp_path / "headline.csv").model.iloc[0] == "Favorite on CV"


@pytest.mark.filterwarnings("ignore:Found unknown categories in columns")
def test_grouped_training_and_inference(trips, tmp_path, monkeypatch):
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    _, holdout = next(split.split(trips, groups=trips.hhid))
    trips.loc[holdout, "agegroup"] = "unseen"
    bundle = ml.train_model(trips, smoke=True)
    metrics = bundle["metrics"]
    assert "unseen" not in bundle["schema"]["categorical"]["agegroup"]
    assert metrics["split"]["test_trips"] == len(holdout)
    for part in [metrics["split"], *metrics["folds"]]:
        assert part["overlap"] == 0
        for side in ["train", "test"]:
            assert min(part[f"{side}_support"].values()) > 0
            assert set(part[f"{side}_support"]) == set(ml.LABELS)
    assert metrics["cv"].keys() == {"Majority", "Logistic Regression", "Random Forest", "XGBoost"}
    assert metrics["cv"][metrics["model"]]["mean"] == max(d["mean"] for d in metrics["cv"].values())
    assert metrics["ablations"].keys() == {"strict", "cumdist", "tripno", "cumdist+tripno"}
    assert np.asarray(metrics["confusion_matrix"]).sum() == len(holdout)
    assert set(bundle["pipeline"].feature_names_in_) == set(ml.FEATURES)
    forbidden = {
        "hhid",
        "persid",
        "tripid",
        "travel_mode",
        "linkmode",
        "triptime",
        "travtime",
        "cumdist",
        "tripno",
        "stop_count",
        "trippoststratweight",
    }
    assert forbidden.isdisjoint(metrics["features"])

    values = trips.iloc[holdout[0]][ml.FEATURES].drop("veh_per_capita").to_dict()
    scores = ml.predict_row(bundle, values)
    assert list(scores) == ml.LABELS and sum(scores.values()) == pytest.approx(1)
    monkeypatch.setattr(ml, "OUTPUT", tmp_path)
    ml.save_bundle(bundle, tmp_path)
    assert ml.load_bundle("revision") is None  # Never serve a smoke run.
    metrics["smoke"] = False
    ml.save_bundle(bundle, tmp_path)
    assert ml.load_bundle("different") is None
    assert ml.predict_row(ml.load_bundle("revision"), values) == scores
    assert json.loads((tmp_path / "metrics.json").read_text()) == metrics


def test_holdout_changes_cannot_influence_model_selection(trips, monkeypatch):
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    _, holdout = next(split.split(trips, groups=trips.hhid))
    fit = ml.fit

    def guard(name, estimator, X, y, numeric):
        assert X.index.intersection(holdout).empty
        return fit(name, estimator, X, y, numeric)

    monkeypatch.setattr(ml, "fit", guard)
    before = ml.train_model(trips, smoke=True)["metrics"]
    trips.loc[holdout, "travel_mode"] = np.roll(trips.loc[holdout, "travel_mode"], 1)
    after = ml.train_model(trips, smoke=True)["metrics"]
    for key in ("model", "cv", "ablations", "folds"):
        assert before[key] == after[key]
    assert before["confusion_matrix"] != after["confusion_matrix"]


def test_reject_missing_modes_and_overlap(trips):
    with pytest.raises(ValueError, match="four target modes"):
        ml.train_model(trips[trips.travel_mode != "Cycling"], smoke=True)
    with pytest.raises(ValueError, match="overlap"):
        ml.split_summary(trips, trips)


def test_refuse_mixed_snapshots(trips):
    trips.loc[0, "build_id"] = "another"
    with pytest.raises(ValueError, match="single published snapshot"):
        ml.train_model(trips, smoke=True)
