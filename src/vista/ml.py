"""Train a pre-departure classifier on one published, household-disjoint snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from src.travel_mode import config, modeling
from src.travel_mode.preprocessing import build_preprocessor

OUTPUT = config.ROOT / "artifacts" / "v2"
LABELS = config.TARGET_CLASSES
SEED = config.RANDOM_STATE
NUMERIC = ["hhsize", "totalvehs", "veh_per_capita"]
CATEGORICAL = [
    "hhinc_group",
    "dwelltype",
    "owndwell",
    "sex",
    "agegroup",
    "relationship",
    "carlicence",
    "anywork",
    "origpurp1",
    "destpurp1",
    "time_period",
    "day_type",
]
SENSITIVITY = ["cumdist", "tripno"]
FEATURES = NUMERIC + CATEGORICAL


def read_snapshot() -> pd.DataFrame:
    """One SQL statement pins feature rows and their publication metadata together."""
    from .db import connect

    columns = ", ".join(FEATURES + SENSITIVITY)  # Static allowlist only.
    with connect() as conn:
        rows = conn.execute(
            f"""
            select batch_id, build_id, hhid, persid, tripid, travel_mode, {columns}
            from vista.mart_ml_features join vista.current_batch using (batch_id)
            order by tripid collate "C"
        """
        )
        return pd.DataFrame.from_records(
            rows.fetchall(), columns=[c.name for c in rows.description]
        )


def split_summary(train, test):
    overlap = len(set(train.hhid) & set(test.hhid))
    if overlap:
        raise ValueError("Household overlap detected")
    summary = {"overlap": overlap}
    for side, frame in [("train", train), ("test", test)]:
        counts = frame.travel_mode.value_counts()
        if frame.travel_mode.isna().any() or set(counts.index) != set(LABELS):
            raise ValueError(f"{side} partition must cover exactly the four target modes")
        summary[f"{side}_trips"] = len(frame)
        summary[f"{side}_households"] = frame.hhid.nunique()
        summary[f"{side}_support"] = counts.to_dict()
    return summary


def fit(name, estimator, X, y, numeric):
    """Start from an unfitted transformer, estimator and weighting scheme on each call."""
    pipe = modeling.build_pipeline(build_preprocessor(numeric, CATEGORICAL), clone(estimator))
    kwargs = {}
    if name == "XGBoost":
        kwargs["model__sample_weight"] = compute_sample_weight("balanced", y)
    return pipe.fit(X, y, **kwargs)


def cross_validate(name, estimator, train, y, folds, extra=()):
    numeric = NUMERIC + list(extra)
    X = train[numeric + CATEGORICAL]
    scores = []
    for tr, val in folds:
        pipe = fit(name, estimator, X.iloc[tr], y[tr], numeric)
        scores.append(float(f1_score(y[val], pipe.predict(X.iloc[val]), average="macro")))
    return {"mean": float(np.mean(scores)), "std": float(np.std(scores)), "scores": scores}


def evaluate(y, predicted):
    p, r, f, n = precision_recall_fscore_support(y, predicted, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro")),
        "confusion_matrix": confusion_matrix(y, predicted).tolist(),
        "per_class": {
            label: dict(
                precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(n[i])
            )
            for i, label in enumerate(LABELS)
        },
    }


@threadpool_limits.wrap(limits=1, user_api="blas")
def train_model(frame: pd.DataFrame, smoke: bool = False) -> dict:
    from src.travel_mode.train import build_schema

    ids = ["batch_id", "build_id", "tripid", "hhid", "persid"]
    if frame[ids].isna().any().any() or frame.tripid.duplicated().any():
        raise ValueError("Missing identifier or duplicate trip")
    if frame.batch_id.nunique() != 1 or frame.build_id.nunique() != 1:
        raise ValueError("Expected a non-empty, single published snapshot")

    # Fix the split without consulting labels. Do not search seeds for better coverage.
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(outer.split(frame, groups=frame.hhid))
    frame = frame.copy()
    for col in NUMERIC + SENSITIVITY:
        frame[col] = pd.to_numeric(frame[col], errors="raise").astype(float)
    for col in CATEGORICAL:
        frame[col] = frame[col].astype(object).fillna(np.nan)

    train, test = frame.iloc[tr], frame.iloc[te]
    split = split_summary(train, test)
    y = pd.Categorical(train.travel_mode, categories=LABELS).codes
    inner = StratifiedGroupKFold(n_splits=2 if smoke else 5, shuffle=True, random_state=SEED)
    folds = list(inner.split(train, y, groups=train.hhid))
    fold_stats = [split_summary(train.iloc[a], train.iloc[b]) for a, b in folds]

    models = {"Majority": DummyClassifier(strategy="most_frequent"), **modeling.get_models()}
    if "XGBoost" not in models:
        raise RuntimeError("V2 requires XGBoost and its OpenMP runtime")
    for name in ("Random Forest", "XGBoost"):
        models[name].set_params(n_jobs=1 if smoke else 4)
        if smoke:
            models[name].set_params(n_estimators=4)

    cv = {}
    for name, estimator in models.items():
        cv[name] = cross_validate(name, estimator, train, y, folds)
        print(f"{name} | training CV macro-F1 {cv[name]['mean']:.4f}", flush=True)
    winner = max(sorted(cv), key=lambda name: cv[name]["mean"])

    # The selected production feature set stays fixed regardless of sensitivity scores.
    ablations = {"strict": cv[winner]}
    for extra in (["cumdist"], ["tripno"], SENSITIVITY):
        ablations["+".join(extra)] = cross_validate(winner, models[winner], train, y, folds, extra)

    pipe = fit(winner, models[winner], train[FEATURES], y, NUMERIC)
    predicted = pipe.predict(test[FEATURES])
    metrics = {
        "batch_id": str(frame.batch_id.iloc[0]),
        "build_id": str(frame.build_id.iloc[0]),
        "model": winner,
        "features": FEATURES,
        "labels": LABELS,
        "seed": SEED,
        "smoke": smoke,
        "split": split,
        "folds": fold_stats,
        "cv": cv,
        "ablations": ablations,
        **evaluate(pd.Categorical(test.travel_mode, categories=LABELS).codes, predicted),
    }
    schema = build_schema(train, NUMERIC, CATEGORICAL)
    return {"pipeline": pipe, "schema": schema, "metrics": metrics}


def save_bundle(bundle, directory: Path):
    """Swap each complete file on the same filesystem. The UI reads only the bundle."""
    directory.mkdir(parents=True, exist_ok=True)
    summary = json.dumps(bundle["metrics"], allow_nan=False, indent=2) + "\n"
    with NamedTemporaryFile(dir=directory, delete=False) as f:
        joblib.dump(bundle, f, compress=3)
    Path(f.name).replace(directory / "model.joblib")
    with NamedTemporaryFile(dir=directory, delete=False, mode="w") as f:
        f.write(summary)
    Path(f.name).replace(directory / "metrics.json")


def load_bundle(build_id):
    """Only use locally trained models for the currently published warehouse build."""
    path = OUTPUT / "model.joblib"
    if not path.is_file():
        return None
    bundle = joblib.load(path)
    if bundle["metrics"]["build_id"] == str(build_id) and not bundle["metrics"]["smoke"]:
        return bundle
    return None


def predict_row(bundle, values: dict) -> dict:
    if values["hhsize"] <= 0:
        raise ValueError("Household size must be positive")
    row = {**values, "veh_per_capita": values["totalvehs"] / values["hhsize"]}
    scores = bundle["pipeline"].predict_proba(pd.DataFrame([row])[FEATURES])[0]
    return dict(zip(bundle["metrics"]["labels"], map(float, scores), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="Use reduced CV and trees for fixtures"
    )
    args = parser.parse_args()
    bundle = train_model(read_snapshot(), smoke=args.smoke)
    save_bundle(bundle, OUTPUT / "smoke" if args.smoke else OUTPUT)
    metrics = bundle["metrics"]
    print(
        f"{metrics['model']} | unseen households: macro-F1 {metrics['macro_f1']:.4f}, "
        f"balanced accuracy {metrics['balanced_accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
