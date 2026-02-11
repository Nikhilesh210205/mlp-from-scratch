"""
Optimizers — Gradient Descent Variants from First Principles.

Each optimizer implements:
    - initialize(layers): set up any internal state (momentum, etc.)
    - step(layers):       update parameters using computed gradients
"""

import numpy as np


class SGD:
    """
    Stochastic Gradient Descent with optional momentum.

    Update rule (with momentum):
        v_W = β · v_W + (1 - β) · dW
        W   = W - α · v_W

    When β = 0, reduces to vanilla gradient descent:
        W = W - α · dW
    """

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.0):
        self.lr = learning_rate
        self.beta = momentum
        self._velocities = []

    def initialize(self, layers):
        self._velocities = []
        for layer in layers:
            self._velocities.append({
                "vW": np.zeros_like(layer.W),
                "vb": np.zeros_like(layer.b),
            })

    def step(self, layers):
        for i, layer in enumerate(layers):
            v = self._velocities[i]

            v["vW"] = self.beta * v["vW"] + (1 - self.beta) * layer.dW
            v["vb"] = self.beta * v["vb"] + (1 - self.beta) * layer.db

            layer.W -= self.lr * v["vW"]
            layer.b -= self.lr * v["vb"]

    def __repr__(self):
        return f"SGD(lr={self.lr}, momentum={self.beta})"


class Adam:
    """
    Adam (Adaptive Moment Estimation) optimizer.

    Maintains exponential moving averages of:
        m (1st moment — mean of gradients)
        v (2nd moment — mean of squared gradients)

    Update rule:
        m = β1 · m + (1 - β1) · dW
        v = β2 · v + (1 - β2) · dW²
        m̂ = m / (1 - β1^t)          # bias correction
        v̂ = v / (1 - β2^t)          # bias correction
        W = W - α · m̂ / (√v̂ + ε)

    Reference: Kingma & Ba, 2015 — "Adam: A Method for Stochastic Optimization"
    """

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ):
        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = epsilon
        self.t = 0
        self._moments = []

    def initialize(self, layers):
        self.t = 0
        self._moments = []
        for layer in layers:
            self._moments.append({
                "mW": np.zeros_like(layer.W),
                "mb": np.zeros_like(layer.b),
                "vW": np.zeros_like(layer.W),
                "vb": np.zeros_like(layer.b),
            })

    def step(self, layers):
        self.t += 1
        for i, layer in enumerate(layers):
            mom = self._moments[i]

            # Update biased first and second moment estimates
            mom["mW"] = self.beta1 * mom["mW"] + (1 - self.beta1) * layer.dW
            mom["mb"] = self.beta1 * mom["mb"] + (1 - self.beta1) * layer.db
            mom["vW"] = self.beta2 * mom["vW"] + (1 - self.beta2) * (layer.dW ** 2)
            mom["vb"] = self.beta2 * mom["vb"] + (1 - self.beta2) * (layer.db ** 2)

            # Bias correction
            mW_hat = mom["mW"] / (1 - self.beta1 ** self.t)
            mb_hat = mom["mb"] / (1 - self.beta1 ** self.t)
            vW_hat = mom["vW"] / (1 - self.beta2 ** self.t)
            vb_hat = mom["vb"] / (1 - self.beta2 ** self.t)

            # Parameter update
            layer.W -= self.lr * mW_hat / (np.sqrt(vW_hat) + self.eps)
            layer.b -= self.lr * mb_hat / (np.sqrt(vb_hat) + self.eps)

    def __repr__(self):
        return f"Adam(lr={self.lr}, β1={self.beta1}, β2={self.beta2})"
