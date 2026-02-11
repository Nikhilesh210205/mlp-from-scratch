"""
Multilayer Perceptron (MLP) — Assembled from First Principles.

This is the top-level network class that composes DenseLayers into
a feedforward neural network with:
    - Configurable architecture  (arbitrary depth and width)
    - Full forward / backward propagation
    - Training loop with loss tracking
    - Mini-batch gradient descent support
    - Train/validation split and early stopping

The entire computational graph is traversed manually; no autograd
or deep learning framework is used.  Only NumPy.

Architecture Diagram (example: 2-layer network)
─────────────────────────────────────────────────
    Input (n₀)
       │
   ┌───┴───┐
   │ Dense₁ │  z₁ = W₁·x + b₁  →  a₁ = ReLU(z₁)
   └───┬───┘
       │
   ┌───┴───┐
   │ Dense₂ │  z₂ = W₂·a₁ + b₂ →  a₂ = Sigmoid(z₂)
   └───┬───┘
       │
    Output (ŷ)
"""

import numpy as np

from .layers import DenseLayer
from .optimizers import SGD


class MLP:
    """
    A fully connected feedforward neural network.

    Example
    -------
    >>> from mlp import MLP, ReLU, Sigmoid, BinaryCrossEntropy, Adam
    >>> model = MLP(loss=BinaryCrossEntropy(), optimizer=Adam(lr=0.001))
    >>> model.add(DenseLayer(2, 16, ReLU()))
    >>> model.add(DenseLayer(16, 1, Sigmoid()))
    >>> history = model.fit(X_train, y_train, epochs=500)
    """

    def __init__(self, loss, optimizer=None, seed: int = 42):
        """
        Parameters
        ----------
        loss : object
            Loss function instance (e.g., BinaryCrossEntropy()).
        optimizer : object, optional
            Optimizer instance (default: SGD with lr=0.01).
        seed : int
            Master seed for reproducibility.
        """
        self.layers = []
        self.loss_fn = loss
        self.optimizer = optimizer or SGD(learning_rate=0.01)
        self.seed = seed
        self.history = {"train_loss": [], "val_loss": []}

    def add(self, layer: DenseLayer):
        """Append a layer to the network."""
        self.layers.append(layer)

    def _forward(self, X: np.ndarray) -> np.ndarray:
        """Full forward pass through all layers."""
        a = X
        for layer in self.layers:
            a = layer.forward(a)
        return a

    def _backward(self, y_pred: np.ndarray, y_true: np.ndarray):
        """
        Full backward pass — Chain Rule through the entire graph.

        Starting from the loss gradient, propagate dL/da backward
        through each layer in reverse order.  Each layer computes
        its own dW, db and returns da_prev for the layer before it.
        """
        da = self.loss_fn.backward(y_pred, y_true)

        for layer in reversed(self.layers):
            da = layer.backward(da)

    def _create_mini_batches(
        self, X: np.ndarray, y: np.ndarray, batch_size: int, rng
    ):
        """Shuffle and partition data into mini-batches."""
        m = X.shape[1]
        indices = rng.permutation(m)
        X_shuffled = X[:, indices]
        y_shuffled = y[:, indices]

        batches = []
        for start in range(0, m, batch_size):
            end = min(start + batch_size, m)
            batches.append((X_shuffled[:, start:end], y_shuffled[:, start:end]))
        return batches

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 1000,
        batch_size: int = None,
        val_split: float = 0.0,
        early_stopping_patience: int = None,
        verbose: bool = True,
        print_every: int = 100,
    ) -> dict:
        """
        Train the network.

        Parameters
        ----------
        X : np.ndarray, shape (n_features, m_samples)
            Training input data (column-vector convention).
        y : np.ndarray, shape (n_outputs, m_samples)
            Training labels.
        epochs : int
            Number of full passes through the training data.
        batch_size : int, optional
            Mini-batch size.  None = full-batch gradient descent.
        val_split : float
            Fraction of data to hold out for validation (0–1).
        early_stopping_patience : int, optional
            Stop training if validation loss doesn't improve for
            this many consecutive epochs.
        verbose : bool
            Print progress during training.
        print_every : int
            Print frequency (in epochs).

        Returns
        -------
        history : dict
            {"train_loss": [...], "val_loss": [...]}
        """
        rng = np.random.default_rng(self.seed)
        self.optimizer.initialize(self.layers)
        self.history = {"train_loss": [], "val_loss": []}

        # ── Train / Validation Split ──
        if val_split > 0:
            m = X.shape[1]
            split = int(m * (1 - val_split))
            indices = rng.permutation(m)
            X_train = X[:, indices[:split]]
            y_train = y[:, indices[:split]]
            X_val = X[:, indices[split:]]
            y_val = y[:, indices[split:]]
        else:
            X_train, y_train = X, y
            X_val, y_val = None, None

        if batch_size is None:
            batch_size = X_train.shape[1]  # full batch

        best_val_loss = np.inf
        patience_counter = 0

        # ── Training Loop ──
        for epoch in range(1, epochs + 1):

            # --- Mini-batch training ---
            batches = self._create_mini_batches(
                X_train, y_train, batch_size, rng
            )

            epoch_loss = 0.0
            for X_batch, y_batch in batches:
                # Forward
                y_pred = self._forward(X_batch)
                batch_loss = self.loss_fn.forward(y_pred, y_batch)
                epoch_loss += batch_loss * X_batch.shape[1]

                # Backward
                self._backward(y_pred, y_batch)

                # Update weights
                self.optimizer.step(self.layers)

            train_loss = epoch_loss / X_train.shape[1]
            self.history["train_loss"].append(train_loss)

            # --- Validation ---
            if X_val is not None:
                val_pred = self._forward(X_val)
                val_loss = self.loss_fn.forward(val_pred, y_val)
                self.history["val_loss"].append(val_loss)

                # Early stopping
                if early_stopping_patience:
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= early_stopping_patience:
                            if verbose:
                                print(
                                    f"[Early Stop] epoch {epoch} — "
                                    f"val_loss hasn't improved for "
                                    f"{early_stopping_patience} epochs."
                                )
                            break

            # --- Logging ---
            if verbose and epoch % print_every == 0:
                msg = f"Epoch {epoch:>5d}/{epochs}  |  train_loss: {train_loss:.6f}"
                if X_val is not None:
                    msg += f"  |  val_loss: {val_loss:.6f}"
                print(msg)

        return self.history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Run forward pass and return raw output activations."""
        return self._forward(X)

    def predict_classes(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Binary classification: threshold raw predictions."""
        return (self.predict(X) >= threshold).astype(int)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        """
        Compute loss and accuracy on a dataset.

        Returns
        -------
        dict with keys: "loss", "accuracy"
        """
        y_pred = self._forward(X)
        loss = self.loss_fn.forward(y_pred, y)

        if y.shape[0] == 1:
            # Binary classification
            preds = (y_pred >= 0.5).astype(int)
        else:
            # Multi-class
            preds = np.argmax(y_pred, axis=0)
            y = np.argmax(y, axis=0)

        accuracy = float(np.mean(preds.flatten() == y.flatten()))
        return {"loss": loss, "accuracy": accuracy}

    def summary(self):
        """Print a summary of the network architecture."""
        print("=" * 55)
        print(f"{'MLP Summary':^55}")
        print("=" * 55)
        total_params = 0
        for i, layer in enumerate(self.layers):
            n_params = layer.W.size + layer.b.size
            total_params += n_params
            print(
                f"  Layer {i+1}: {layer.n_in:>4d} → {layer.n_out:<4d}  "
                f"{str(layer.activation):<12s}  "
                f"params: {n_params:,}"
            )
        print("-" * 55)
        print(f"  Total parameters: {total_params:,}")
        print(f"  Loss function:    {self.loss_fn}")
        print(f"  Optimizer:        {self.optimizer}")
        print("=" * 55)

    def __repr__(self):
        layers_str = "\n  ".join(str(l) for l in self.layers)
        return f"MLP(\n  {layers_str}\n  loss={self.loss_fn}\n)"
