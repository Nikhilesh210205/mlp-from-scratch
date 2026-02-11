"""
Example: Solving XOR — The Problem That Started It All
======================================================

The XOR problem is historically significant: Minsky & Papert (1969)
proved that a single-layer perceptron CANNOT learn XOR, contributing
to the first "AI Winter."

A 2-layer MLP, however, solves it trivially — demonstrating why
depth matters in neural networks.

This example uses the classic 4-point XOR truth table, then
generalizes to a noisy cloud version.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from mlp import MLP, DenseLayer, ReLU, Sigmoid, Tanh, BinaryCrossEntropy, SGD, Adam
from mlp.datasets import make_xor
from mlp.viz import plot_loss_curve, plot_decision_boundary


def classic_xor():
    """Train on the exact 4-point XOR truth table."""
    print("=" * 50)
    print("  Classic XOR (4 data points)")
    print("=" * 50)

    # The original XOR truth table
    X = np.array([[0, 0, 1, 1],
                   [0, 1, 0, 1]], dtype=np.float64)
    y = np.array([[0, 1, 1, 0]], dtype=np.float64)

    model = MLP(
        loss=BinaryCrossEntropy(),
        optimizer=SGD(learning_rate=1.0, momentum=0.9),
        seed=42,
    )
    model.add(DenseLayer(2, 8, Tanh(), seed=1))
    model.add(DenseLayer(8, 1, Sigmoid(), seed=2))

    history = model.fit(X, y, epochs=2000, verbose=True, print_every=500)

    predictions = model.predict(X)
    print("\nPredictions vs Ground Truth:")
    for i in range(4):
        pred = predictions[0, i]
        true = int(y[0, i])
        print(f"  ({int(X[0,i])}, {int(X[1,i])}) → ŷ = {pred:.4f}  |  y = {true}")

    results = model.evaluate(X, y)
    print(f"\n  Accuracy: {results['accuracy']*100:.0f}%")
    return results["accuracy"]


def noisy_xor():
    """Train on a noisy cloud version of XOR."""
    print("\n" + "=" * 50)
    print("  Noisy XOR (400 data points)")
    print("=" * 50)

    X, y = make_xor(n_samples=400, noise=0.15, seed=42)

    split = int(0.8 * X.shape[1])
    X_train, y_train = X[:, :split], y[:, :split]
    X_test, y_test = X[:, split:], y[:, split:]

    model = MLP(
        loss=BinaryCrossEntropy(),
        optimizer=Adam(learning_rate=0.01),
        seed=42,
    )
    model.add(DenseLayer(2, 16, ReLU(), seed=1))
    model.add(DenseLayer(16, 8, ReLU(), seed=2))
    model.add(DenseLayer(8, 1, Sigmoid(), seed=3))

    model.summary()

    history = model.fit(
        X_train, y_train,
        epochs=500,
        batch_size=32,
        verbose=True,
        print_every=100,
    )

    results = model.evaluate(X_test, y_test)
    print(f"\n  Test Accuracy: {results['accuracy']*100:.1f}%")

    plot_decision_boundary(
        model, X_test, y_test,
        title=f"XOR — Test Accuracy: {results['accuracy']*100:.1f}%",
        save_path="assets/xor_boundary.png",
    )
    return results["accuracy"]


if __name__ == "__main__":
    acc1 = classic_xor()
    acc2 = noisy_xor()

    assert acc1 == 1.0, f"Classic XOR should be 100%, got {acc1:.0%}"
    assert acc2 > 0.85, f"Noisy XOR accuracy too low: {acc2:.2%}"
    print("\n✓ All XOR checks passed.")
