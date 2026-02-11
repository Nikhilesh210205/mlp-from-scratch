"""
Loss Functions — Implemented from First Principles.

Each loss provides:
    - forward(y_pred, y_true) → scalar loss
    - backward(y_pred, y_true) → gradient dL/dŷ  (shape matches y_pred)

All functions operate on arrays of shape (n_features, m_samples)
following the column-vector convention used throughout this library.
"""

import numpy as np


class BinaryCrossEntropy:
    """
    L = -1/m  Σ [ y·log(ŷ) + (1-y)·log(1-ŷ) ]

    Gradient:
        dL/dŷ = -1/m  · [ y/ŷ  -  (1-y)/(1-ŷ) ]

    Used with Sigmoid output for binary classification.
    """

    EPS = 1e-8  # clip to prevent log(0)

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        m = y_true.shape[1]
        y_pred_clipped = np.clip(y_pred, self.EPS, 1 - self.EPS)

        loss = -(1 / m) * np.sum(
            y_true * np.log(y_pred_clipped)
            + (1 - y_true) * np.log(1 - y_pred_clipped)
        )
        return float(np.squeeze(loss))

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        m = y_true.shape[1]
        y_pred_clipped = np.clip(y_pred, self.EPS, 1 - self.EPS)

        return -(1 / m) * (
            y_true / y_pred_clipped - (1 - y_true) / (1 - y_pred_clipped)
        )

    def __repr__(self):
        return "BinaryCrossEntropy()"


class CategoricalCrossEntropy:
    """
    L = -1/m  Σ_i Σ_j  y_ij · log(ŷ_ij)

    When paired with Softmax output, the combined gradient simplifies to:
        dL/dz = ŷ - y       (computed here for convenience)

    Used for multi-class classification.
    """

    EPS = 1e-8

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        m = y_true.shape[1]
        y_pred_clipped = np.clip(y_pred, self.EPS, 1.0)
        loss = -(1 / m) * np.sum(y_true * np.log(y_pred_clipped))
        return float(np.squeeze(loss))

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        # Combined softmax + cross-entropy gradient
        m = y_true.shape[1]
        return (1 / m) * (y_pred - y_true)

    def __repr__(self):
        return "CategoricalCrossEntropy()"


class MeanSquaredError:
    """
    L = 1/(2m) · Σ (ŷ - y)²

    Gradient:
        dL/dŷ = 1/m · (ŷ - y)

    Used for regression tasks.
    """

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        m = y_true.shape[1]
        loss = (1 / (2 * m)) * np.sum((y_pred - y_true) ** 2)
        return float(np.squeeze(loss))

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        m = y_true.shape[1]
        return (1 / m) * (y_pred - y_true)

    def __repr__(self):
        return "MeanSquaredError()"
