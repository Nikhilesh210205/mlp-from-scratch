"""
Dense (Fully Connected) Layer — Implemented from First Principles.

Forward pass:
    z = W · a_prev + b          (linear transformation)
    a = activation(z)           (non-linear activation)

Backward pass (Chain Rule applied through the computational graph):
    dz = activation.backward(da)        # gradient through activation
    dW = dz · a_prev^T                  # weight gradient (loss already averaged)
    db = Σ dz   (over samples)          # bias gradient
    da_prev = W^T · dz                  # gradient to propagate backward

Weight Initialization:
    - He initialization for ReLU:      W ~ N(0, √(2/n_in))
    - Xavier initialization otherwise: W ~ N(0, √(1/n_in))
"""

import numpy as np

from .activations import ReLU


class DenseLayer:
    """A single fully connected layer with configurable activation."""

    def __init__(self, n_in: int, n_out: int, activation, seed: int = None):
        """
        Parameters
        ----------
        n_in : int
            Number of input features (neurons in previous layer).
        n_out : int
            Number of output neurons in this layer.
        activation : object
            An activation instance (e.g., ReLU(), Sigmoid()).
        seed : int, optional
            Random seed for reproducible weight initialization.
        """
        self.n_in = n_in
        self.n_out = n_out
        self.activation = activation

        rng = np.random.default_rng(seed)

        # ── Weight Initialization ──
        if isinstance(activation, ReLU):
            # He initialization: better gradient flow for ReLU
            scale = np.sqrt(2.0 / n_in)
        else:
            # Xavier / Glorot initialization
            scale = np.sqrt(1.0 / n_in)

        self.W = rng.normal(0, scale, size=(n_out, n_in))
        self.b = np.zeros((n_out, 1))

        # ── Cache (populated during forward pass) ──
        self.a_prev = None  # input to this layer
        self.z = None       # pre-activation

        # ── Gradients (populated during backward pass) ──
        self.dW = None
        self.db = None

    def forward(self, a_prev: np.ndarray) -> np.ndarray:
        """
        Forward propagation through this layer.

        Parameters
        ----------
        a_prev : np.ndarray, shape (n_in, m)
            Activations from the previous layer (or input data).

        Returns
        -------
        a : np.ndarray, shape (n_out, m)
            Activations after applying linear transform + activation.
        """
        self.a_prev = a_prev
        self.z = self.W @ a_prev + self.b              # linear
        a = self.activation.forward(self.z)             # non-linear
        return a

    def backward(self, da: np.ndarray) -> np.ndarray:
        """
        Backward propagation through this layer.

        Applies the chain rule:
            dz = da ⊙ σ'(z)
            dW = (1/m) dz · a_prev^T
            db = (1/m) Σ dz
            da_prev = W^T · dz

        Parameters
        ----------
        da : np.ndarray, shape (n_out, m)
            Upstream gradient (dL/da for this layer).

        Returns
        -------
        da_prev : np.ndarray, shape (n_in, m)
            Gradient to pass to the previous layer.
        """
        dz = self.activation.backward(da)               # through activation
        self.dW = dz @ self.a_prev.T                     # weight gradient
        self.db = np.sum(dz, axis=1, keepdims=True)      # bias gradient
        da_prev = self.W.T @ dz                          # propagate backward

        return da_prev

    def __repr__(self):
        return (
            f"DenseLayer(in={self.n_in}, out={self.n_out}, "
            f"activation={self.activation})"
        )
