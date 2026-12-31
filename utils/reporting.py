"""Plots shared by the original VISTA analyses."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


def save_figure(fig, path, *, announce=True):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    if announce:
        print(f"   Saved: {path}")
    plt.close(fig)


def plot_clusters(features, labels, *, title, cmap, path, centers=None):
    pca = PCA(n_components=2)
    points = pca.fit_transform(features)
    variance = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(12, 8))
    scatter = ax.scatter(points[:, 0], points[:, 1], c=labels, cmap=cmap, alpha=0.6, s=30)
    ax.set_xlabel(f"PC1 ({variance[0] * 100:.1f}% variance)", fontsize=12)
    ax.set_ylabel(f"PC2 ({variance[1] * 100:.1f}% variance)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    fig.colorbar(scatter, label="Cluster", ax=ax)
    if centers is not None:
        projected = pca.transform(centers)
        ax.scatter(
            projected[:, 0], projected[:, 1], c="red", marker="X", s=200,
            edgecolors="black", linewidths=2, label="Cluster Centers",
        )
        ax.legend()
    save_figure(fig, path)


def plot_cluster_sizes(ax, counts, *, title, unit, color, offset):
    positions = range(len(counts))
    ax.bar(positions, counts.values, color=color, alpha=0.7)
    ax.set_xlabel("Cluster", fontsize=12)
    ax.set_ylabel(f"Number of {unit}", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(positions)
    for index, count in enumerate(counts.values):
        ax.text(index, count + offset, str(count), ha="center", va="bottom")


def plot_feature_ranking(ax, importance, model, color):
    top = importance.head(15)
    ax.barh(range(len(top)), top["importance"], color=color)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["feature"], fontsize=8)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top 15 Features ({model})")
    ax.invert_yaxis()


def plot_scores(ax, labels, precision, recall, f1):
    x = np.arange(len(labels))
    width = 0.25
    ax.bar(x - width, precision, width, label="Precision", alpha=0.8)
    ax.bar(x, recall, width, label="Recall", alpha=0.8)
    ax.bar(x + width, f1, width, label="F1-Score", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.legend()
    ax.set_ylim([0, 1])
