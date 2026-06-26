"""Model definitions and end-to-end pipeline assembly.

Every estimator is configured to *counter the heavy class imbalance*
(Car ~78%). Tree/linear models use ``class_weight='balanced'``; XGBoost uses
per-sample weights supplied at fit time (see ``train.py``).
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from . import config

try:  # XGBoost is optional; degrade gracefully if its native lib is missing.
    from xgboost import XGBClassifier

    _HAS_XGB = True
except Exception:  # pragma: no cover - environment dependent
    _HAS_XGB = False


def get_models(include_xgb: bool = True) -> dict:
    """Return a dict of {name: estimator} with imbalance handling baked in."""
    models: dict = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=15,
            min_samples_split=20,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        ),
    }
    if include_xgb and _HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
    return models


def build_pipeline(preprocessor: ColumnTransformer, estimator) -> Pipeline:
    """Wrap a preprocessor + estimator into a single fit/predict Pipeline."""
    return Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])


def has_xgboost() -> bool:
    return _HAS_XGB
