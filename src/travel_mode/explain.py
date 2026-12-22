"""SHAP explainability for the trained tree model.

Produces a global feature-importance bar chart (mean |SHAP| across classes and
samples) over the v1 data, including training rows. Describes associations only.

Usage
-----
    python -m src.travel_mode.explain --feature-set pretrip
"""

from __future__ import annotations

import argparse

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config, data


def _transform(bundle, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Run the fitted preprocessor and return (matrix, feature_names)."""
    pre = bundle["pipeline"].named_steps["preprocess"]
    Xt = pre.transform(X)
    names = list(pre.get_feature_names_out())
    return Xt, names


def global_shap_importance(bundle, X: pd.DataFrame, max_samples: int = 1500) -> pd.DataFrame:
    """Return a DataFrame of features ranked by mean |SHAP| value."""
    import shap

    if len(X) > max_samples:
        X = X.sample(max_samples, random_state=config.RANDOM_STATE)
    Xt, names = _transform(bundle, X)
    model = bundle["pipeline"].named_steps["model"]

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(Xt)

    # Normalise to mean |shap| per feature, averaged over classes if multiclass.
    arr = np.asarray(values)
    if arr.ndim == 3:  # (samples, features, classes) or (classes, samples, features)
        if arr.shape[-1] == len(names):  # (classes, samples, features)
            mean_abs = np.abs(arr).mean(axis=(0, 1))
        else:  # (samples, features, classes)
            mean_abs = np.abs(arr).mean(axis=(0, 2))
    else:  # (samples, features)
        mean_abs = np.abs(arr).mean(axis=0)

    return (
        pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def plot_global_importance(importance: pd.DataFrame, title: str, out_path, top: int = 20) -> None:
    sub = importance.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(5, 0.35 * len(sub))))
    ax.barh(sub["feature"], sub["mean_abs_shap"], color="#3b7dd8")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="SHAP explainability report.")
    parser.add_argument("--feature-set", default="pretrip", choices=config.FEATURE_SETS)
    args = parser.parse_args()

    bundle = joblib.load(config.MODELS_DIR / f"best_model_{args.feature_set}.joblib")
    X, _, _, _ = data.load_dataset(args.feature_set)

    importance = global_shap_importance(bundle, X)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    importance.to_csv(
        config.METRICS_DIR / f"{args.feature_set}_shap_importance.csv", index=False
    )

    out = config.FIGURES_DIR / f"{args.feature_set}_shap_importance.png"
    plot_global_importance(
        importance,
        f"V1 sampled SHAP associations — {bundle['model_name']} ({args.feature_set})",
        out,
    )
    print(f"Saved SHAP importance figure: {out}")
    print(importance.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
