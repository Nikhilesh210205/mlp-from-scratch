"""
Activation Functions — Implemented from First Principles.

Each activation is a callable class with:
    - forward(z):  computes the activation  a = σ(z)
    - backward(da): computes dz = da ⊙ σ'(z)   (element-wise)

The last input `z` is cached during forward() so that backward()
can compute the local gradient without recomputation.
"""

import numpy as np


class Sigmoid:
    """
    σ(z) = 1 / (1 + e^(-z))

    Derivative: σ'(z) = σ(z) · (1 - σ(z))

    Properties:
        - Output range: (0, 1)
        - Smooth, differentiable everywhere
        - Prone to vanishing gradients for |z| >> 0
    """

    def __init__(self):
        self.cache = None

    def forward(self, z: np.ndarray) -> np.ndarray:
        # Numerically stable sigmoid
        a = np.where(
            z >= 0,
            1.0 / (1.0 + np.exp(-z)),
            np.exp(z) / (1.0 + np.exp(z)),
        )
        self.cache = a
        return a

    def backward(self, da: np.ndarray) -> np.ndarray:
        a = self.cache
        return da * a * (1 - a)

    def __repr__(self):
        return "Sigmoid()"


class ReLU:
    """
    ReLU(z) = max(0, z)

    Derivative:
        ReLU'(z) = 1  if z > 0
                    0  if z ≤ 0

    Properties:
        - Computationally efficient
        - Mitigates vanishing gradient (for z > 0)
        - "Dying ReLU" problem when neurons saturate at 0
    """

    def __init__(self):
        self.cache = None

    def forward(self, z: np.ndarray) -> np.ndarray:
        self.cache = z
        return np.maximum(0, z)

    def backward(self, da: np.ndarray) -> np.ndarray:
        z = self.cache
        return da * (z > 0).astype(np.float64)

    def __repr__(self):
        return "ReLU()"


class Tanh:
    """
    tanh(z) = (e^z - e^(-z)) / (e^z + e^(-z))

    Derivative: tanh'(z) = 1 - tanh²(z)

    Properties:
        - Output range: (-1, 1)  → zero-centered
        - Stronger gradients than Sigmoid near origin
        - Still suffers vanishing gradients at saturation
    """

    def __init__(self):
        self.cache = None

    def forward(self, z: np.ndarray) -> np.ndarray:
        a = np.tanh(z)
        self.cache = a
        return a

    def backward(self, da: np.ndarray) -> np.ndarray:
        a = self.cache
        return da * (1 - a ** 2)

    def __repr__(self):
        return "Tanh()"


class Softmax:
    """
    softmax(z)_i = e^(z_i) / Σ_j e^(z_j)

    Note: When paired with CategoricalCrossEntropy, the combined
    gradient simplifies to (ŷ - y), so backward() here assumes
    that the upstream gradient `da` already accounts for this.
    For standalone use, the full Jacobian would be needed.

    Properties:
        - Output is a valid probability distribution (sums to 1)
        - Used for multi-class classification output layers
    """

    def __init__(self):
        self.cache = None

    def forward(self, z: np.ndarray) -> np.ndarray:
        # Numerical stability: subtract max per sample
        shifted = z - np.max(z, axis=0, keepdims=True)
        exp_z = np.exp(shifted)
        a = exp_z / np.sum(exp_z, axis=0, keepdims=True)
        self.cache = a
        return a

    def backward(self, da: np.ndarray) -> np.ndarray:
        # When used with CategoricalCrossEntropy, da is already (ŷ - y)
        return da

    def __repr__(self):
        return "Softmax()"
