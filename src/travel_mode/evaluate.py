"""Evaluation metrics and figures.

The headline metric is **macro-F1** (and balanced accuracy), not raw accuracy,
because accuracy is misleading when one class (Car) dominates ~78% of trips.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_metrics(y_true, y_pred) -> dict:
    """Return a dict of headline classification metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }


def per_class_report(y_true, y_pred, labels) -> pd.DataFrame:
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    return pd.DataFrame(report).transpose()


def plot_confusion_matrix(y_true, y_pred, labels, title, out_path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1) * 100
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Count"},
        ax=ax,
    )
    ax.set_xlabel("Predicted mode")
    ax.set_ylabel("True mode")
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(report_df: pd.DataFrame, labels, title, out_path) -> None:
    sub = report_df.loc[labels, ["precision", "recall", "f1-score"]]
    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(x - width, sub["precision"], width, label="Precision", alpha=0.85)
    ax.bar(x, sub["recall"], width, label="Recall", alpha=0.85)
    ax.bar(x + width, sub["f1-score"], width, label="F1", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title(title, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(results_df: pd.DataFrame, out_path) -> None:
    metrics = ["accuracy", "balanced_accuracy", "macro_f1"]
    x = np.arange(len(results_df))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, m in enumerate(metrics):
        ax.bar(x + (i - 1) * width, results_df[m], width, label=m, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["model"], rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison (test set)", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_feature_set_comparison(summary_df: pd.DataFrame, out_path) -> None:
    """Bar chart contrasting feature sets (the leakage story) on macro-F1."""
    pivot = summary_df.pivot(index="feature_set", columns="model", values="macro_f1")
    ax = pivot.plot(kind="bar", figsize=(10, 6), width=0.8)
    ax.set_ylabel("Macro-F1 (test)")
    ax.set_ylim(0, 1)
    ax.set_title(
        "Macro-F1 by feature set: the cost of removing leakage", fontweight="bold"
    )
    ax.set_xlabel("Feature set")
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
