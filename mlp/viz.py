"""
Visualization utilities for MLP training and evaluation.

Generates publication-quality plots:
    - Training / validation loss curves
    - 2D decision boundary visualization
    - Accuracy over epochs
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def plot_loss_curve(history: dict, save_path: str = None):
    """Plot training (and optionally validation) loss over epochs."""
    fig, ax = plt.subplots(figsize=(8, 5))

    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)

    if history.get("val_loss"):
        ax.plot(epochs, history["val_loss"], label="Val Loss",
                linewidth=2, linestyle="--")

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title("Training Loss Curve", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved → {save_path}")
    return fig


def plot_decision_boundary(
    model,
    X: np.ndarray,
    y: np.ndarray,
    title: str = "Decision Boundary",
    resolution: float = 0.02,
    save_path: str = None,
):
    """
    Visualize the learned decision boundary for 2D input data.

    Parameters
    ----------
    model : MLP
        Trained model with a predict() method.
    X : np.ndarray, shape (2, m)
        Input features (2D only).
    y : np.ndarray, shape (1, m)
        Binary labels.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    x_min, x_max = X[0].min() - 0.5, X[0].max() + 0.5
    y_min, y_max = X[1].min() - 0.5, X[1].max() + 0.5

    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, resolution),
        np.arange(y_min, y_max, resolution),
    )

    grid_input = np.c_[xx.ravel(), yy.ravel()].T  # shape (2, n_points)
    Z = model.predict(grid_input)

    if Z.shape[0] == 1:
        Z = (Z >= 0.5).astype(int).reshape(xx.shape)
    else:
        Z = np.argmax(Z, axis=0).reshape(xx.shape)

    cmap_bg = ListedColormap(["#FFAAAA", "#AAAAFF"])
    cmap_pts = ListedColormap(["#FF0000", "#0000FF"])

    ax.contourf(xx, yy, Z, alpha=0.4, cmap=cmap_bg)

    y_flat = y.flatten()
    ax.scatter(
        X[0, y_flat == 0], X[1, y_flat == 0],
        c="red", edgecolors="k", s=40, label="Class 0",
    )
    ax.scatter(
        X[0, y_flat == 1], X[1, y_flat == 1],
        c="blue", edgecolors="k", s=40, label="Class 1",
    )

    ax.set_xlabel("$x_1$", fontsize=12)
    ax.set_ylabel("$x_2$", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved → {save_path}")
    return fig
