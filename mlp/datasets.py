"""
Synthetic Dataset Generators — No external ML library dependencies.

All datasets return data in column-vector convention:
    X: shape (n_features, m_samples)
    y: shape (1, m_samples)         for binary classification
    y: shape (n_classes, m_samples) for multi-class (one-hot)
"""

import numpy as np


def make_moons(n_samples: int = 500, noise: float = 0.1, seed: int = 42):
    """
    Generate two interleaving half-circles (moons).

    This is a classic non-linearly separable binary classification
    problem — a linear model will fail, but a 2-layer MLP can solve it.
    """
    rng = np.random.default_rng(seed)
    n = n_samples // 2

    # Upper moon
    theta1 = np.linspace(0, np.pi, n)
    x1 = np.cos(theta1)
    y1 = np.sin(theta1)

    # Lower moon (shifted)
    theta2 = np.linspace(0, np.pi, n)
    x2 = 1 - np.cos(theta2)
    y2 = 1 - np.sin(theta2) - 0.5

    X = np.vstack([
        np.concatenate([x1, x2]),
        np.concatenate([y1, y2]),
    ])  # shape (2, n_samples)

    X += rng.normal(0, noise, X.shape)

    labels = np.concatenate([np.zeros(n), np.ones(n)]).reshape(1, -1)

    # Shuffle
    idx = rng.permutation(n_samples)
    return X[:, idx], labels[:, idx]


def make_spirals(n_samples: int = 500, noise: float = 0.15, seed: int = 42):
    """
    Generate two interleaving spirals — a significantly harder
    non-linear classification problem requiring deeper networks.
    """
    rng = np.random.default_rng(seed)
    n = n_samples // 2

    theta = np.linspace(0, 2.5 * np.pi, n)
    r = np.linspace(0.5, 3, n)

    x1 = r * np.cos(theta) + rng.normal(0, noise, n)
    y1 = r * np.sin(theta) + rng.normal(0, noise, n)

    x2 = r * np.cos(theta + np.pi) + rng.normal(0, noise, n)
    y2 = r * np.sin(theta + np.pi) + rng.normal(0, noise, n)

    X = np.vstack([
        np.concatenate([x1, x2]),
        np.concatenate([y1, y2]),
    ])

    labels = np.concatenate([np.zeros(n), np.ones(n)]).reshape(1, -1)

    idx = rng.permutation(n_samples)
    return X[:, idx], labels[:, idx]


def make_xor(n_samples: int = 400, noise: float = 0.15, seed: int = 42):
    """
    Generate XOR pattern — the foundational problem that proved
    single-layer perceptrons are insufficient (Minsky & Papert, 1969).

    A 2-layer MLP can learn this easily.
    """
    rng = np.random.default_rng(seed)
    n = n_samples // 4

    centers = [(0, 0), (1, 1), (0, 1), (1, 0)]
    labels_per_cluster = [0, 0, 1, 1]

    X_list, y_list = [], []
    for (cx, cy), label in zip(centers, labels_per_cluster):
        X_list.append(rng.normal([cx, cy], noise, size=(n, 2)))
        y_list.append(np.full(n, label))

    X = np.vstack(X_list).T  # shape (2, m)
    y = np.concatenate(y_list).reshape(1, -1)

    idx = rng.permutation(n_samples)
    return X[:, idx], y[:, idx]


def make_circles(n_samples: int = 500, noise: float = 0.05, seed: int = 42):
    """Generate concentric circles (inner / outer class)."""
    rng = np.random.default_rng(seed)
    n = n_samples // 2

    theta = rng.uniform(0, 2 * np.pi, n)

    # Inner circle
    r_inner = 0.5 + rng.normal(0, noise, n)
    x_inner = r_inner * np.cos(theta)
    y_inner = r_inner * np.sin(theta)

    # Outer circle
    r_outer = 1.5 + rng.normal(0, noise, n)
    x_outer = r_outer * np.cos(theta)
    y_outer = r_outer * np.sin(theta)

    X = np.vstack([
        np.concatenate([x_inner, x_outer]),
        np.concatenate([y_inner, y_outer]),
    ])

    labels = np.concatenate([np.zeros(n), np.ones(n)]).reshape(1, -1)

    idx = rng.permutation(n_samples)
    return X[:, idx], labels[:, idx]
