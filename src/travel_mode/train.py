"""Train, evaluate and persist travel-mode classifiers.

Usage
-----
    python -m src.travel_mode.train --feature-set pretrip
    python -m src.travel_mode.train --feature-set all
    python -m src.travel_mode.train --experiment   # run every feature set

Outputs land in ``artifacts/`` (models, metrics, figures).
"""

from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from . import config, data, evaluate, modeling
from .preprocessing import build_preprocessor


def _ensure_dirs() -> None:
    for d in (config.MODELS_DIR, config.METRICS_DIR, config.FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def cross_val_macro_f1(
    pipeline, X, y, needs_sample_weight: bool, n_splits: int = 5
) -> tuple[float, float]:
    """Stratified K-fold macro-F1 (handles XGBoost sample weights)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
    scores = []
    for train_idx, val_idx in skf.split(X, y):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        fold_pipeline = clone(pipeline)
        if needs_sample_weight:
            sw = compute_sample_weight("balanced", y_tr)
            fold_pipeline.fit(X_tr, y_tr, model__sample_weight=sw)
        else:
            fold_pipeline.fit(X_tr, y_tr)
        y_hat = fold_pipeline.predict(X_val)
        scores.append(
            evaluate.compute_metrics(y_val, y_hat)["macro_f1"]
        )
    return float(np.mean(scores)), float(np.std(scores))


def build_schema(X: pd.DataFrame, numeric, categorical) -> dict:
    """Persist input ranges / categories so the demo can build widgets."""
    schema = {"numeric": {}, "categorical": {}}
    for col in numeric:
        series = pd.to_numeric(X[col], errors="coerce")
        schema["numeric"][col] = {
            "min": float(series.min()),
            "median": float(series.median()),
            "max": float(series.max()),
        }
    for col in categorical:
        values = sorted(v for v in X[col].dropna().astype(str).unique())
        schema["categorical"][col] = values
    return schema


def rank_by_cv(results: pd.DataFrame) -> pd.DataFrame:
    """Use the same deterministic ordering for persistence and every export."""
    return results.sort_values(
        ["feature_set", "cv_macro_f1", "model"], ascending=[True, False, True],
        ignore_index=True,
    )


def run_feature_set(
    feature_set_name: str, include_xgb: bool, n_splits: int, rebuild: bool
) -> pd.DataFrame:
    """Train all models for one feature set; return a results DataFrame."""
    print(f"\n{'=' * 70}\nFEATURE SET: {feature_set_name}\n{'=' * 70}")

    X, y_labels, numeric, categorical = data.load_dataset(feature_set_name, rebuild=rebuild)
    print(f"  Samples: {len(X)} | numeric: {len(numeric)} | categorical: {len(categorical)}")

    le = LabelEncoder()
    y = le.fit_transform(y_labels)
    labels = list(range(len(le.classes_)))
    class_names = list(le.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )

    models = modeling.get_models(include_xgb=include_xgb)
    rows = []
    fitted = {}

    for name, estimator in models.items():
        needs_sw = name == "XGBoost"
        pre = build_preprocessor(numeric, categorical)
        pipe = modeling.build_pipeline(pre, estimator)

        cv_mean, cv_std = cross_val_macro_f1(pipe, X_train, y_train, needs_sw, n_splits)

        if needs_sw:
            sw = compute_sample_weight("balanced", y_train)
            pipe.fit(X_train, y_train, model__sample_weight=sw)
        else:
            pipe.fit(X_train, y_train)

        fitted[name] = pipe
        rows.append({
            "model": name, "feature_set": feature_set_name,
            "cv_macro_f1": cv_mean, "cv_macro_f1_std": cv_std,
        })

    # Freeze selection before computing the historical test-set comparison.
    ranked = rank_by_cv(pd.DataFrame(rows))
    best_name = ranked.iloc[0]["model"]
    results = []
    for row in ranked.to_dict(orient="records"):
        name = row["model"]
        cv_mean, cv_std = row["cv_macro_f1"], row["cv_macro_f1_std"]
        y_pred = fitted[name].predict(X_test)
        metrics = evaluate.compute_metrics(y_test, y_pred)
        results.append({**metrics, **row, "selected_by_cv": name == best_name})

        print(
            f"  {name:<20} CV macro-F1={cv_mean:.3f}±{cv_std:.3f} | "
            f"test macro-F1={metrics['macro_f1']:.3f} | "
            f"bal-acc={metrics['balanced_accuracy']:.3f} | acc={metrics['accuracy']:.3f}"
        )

        report = evaluate.per_class_report(y_test, y_pred, labels)
        report.index = [
            class_names[int(i)] if str(i).isdigit() else i for i in report.index
        ]
        report.to_csv(
            config.METRICS_DIR / f"{feature_set_name}_{name.replace(' ', '_').lower()}_report.csv"
        )

    results = pd.DataFrame(results)
    results.to_csv(
        config.METRICS_DIR / f"{feature_set_name}_model_comparison.csv", index=False
    )

    # Persist the best model + figures for this feature set.
    best_pipe = fitted[best_name]
    y_pred_best = best_pipe.predict(X_test)

    evaluate.plot_model_comparison(
        results, config.FIGURES_DIR / f"{feature_set_name}_model_comparison.png"
    )
    evaluate.plot_confusion_matrix(
        y_test,
        y_pred_best,
        labels,
        f"Confusion matrix — {best_name} ({feature_set_name})",
        config.FIGURES_DIR / f"{feature_set_name}_confusion_matrix.png",
    )
    best_report = evaluate.per_class_report(y_test, y_pred_best, labels)
    best_report.index = [
        class_names[int(i)] if str(i).isdigit() else i for i in best_report.index
    ]
    evaluate.plot_per_class_f1(
        best_report,
        class_names,
        f"Per-class performance — {best_name} ({feature_set_name})",
        config.FIGURES_DIR / f"{feature_set_name}_per_class.png",
    )

    bundle = {
        "pipeline": best_pipe,
        "model_name": best_name,
        "feature_set": feature_set_name,
        "numeric": numeric,
        "categorical": categorical,
        "class_names": class_names,
        "schema": build_schema(X_train, numeric, categorical),
    }
    joblib.dump(bundle, config.MODELS_DIR / f"best_model_{feature_set_name}.joblib")
    print(f"  -> saved best model: {best_name}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VISTA travel-mode classifiers.")
    parser.add_argument(
        "--feature-set",
        default="pretrip",
        choices=config.FEATURE_SETS,
        help="Which feature set to train on.",
    )
    parser.add_argument(
        "--experiment",
        action="store_true",
        help="Train every feature set and produce a leakage-comparison report.",
    )
    parser.add_argument("--no-xgb", action="store_true", help="Skip XGBoost.")
    parser.add_argument("--cv", type=int, default=5, help="Stratified K-fold splits.")
    parser.add_argument(
        "--rebuild", action="store_true", help="Rebuild clean table from raw CSVs."
    )
    args = parser.parse_args()

    _ensure_dirs()
    include_xgb = not args.no_xgb and modeling.has_xgboost()

    sets = config.FEATURE_SETS if args.experiment else [args.feature_set]
    all_results = [
        run_feature_set(name, include_xgb, args.cv, args.rebuild) for name in sets
    ]

    summary = rank_by_cv(pd.concat(all_results, ignore_index=True))
    summary.to_csv(config.METRICS_DIR / "summary_all.csv", index=False)

    if args.experiment:
        evaluate.plot_feature_set_comparison(
            summary, config.FIGURES_DIR / "feature_set_comparison.png"
        )
        headline = summary.loc[
            summary["selected_by_cv"],
            ["feature_set", "model", "cv_macro_f1", "accuracy", "balanced_accuracy", "macro_f1"],
        ]
        headline.to_csv(config.METRICS_DIR / "headline.csv", index=False)
        print("\nHEADLINE (best model per feature set):")
        print(headline.to_string(index=False))
        with open(config.METRICS_DIR / "headline.json", "w") as f:
            json.dump(headline.to_dict(orient="records"), f, indent=2)

    print("\nDone. Artifacts written to:", config.ARTIFACTS_DIR)


if __name__ == "__main__":
    main()
