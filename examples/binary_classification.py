"""
Example: Binary Classification on the Moons Dataset
====================================================

Demonstrates the full MLP pipeline:
    1. Generate a non-linearly separable dataset
    2. Build a 2-hidden-layer network from scratch
    3. Train with Adam optimizer and Binary Cross-Entropy loss
    4. Evaluate accuracy and visualize decision boundary

Expected result: ~95%+ test accuracy, smooth decision boundary.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mlp import MLP, DenseLayer, ReLU, Sigmoid, BinaryCrossEntropy, Adam
from mlp.datasets import make_moons
from mlp.viz import plot_loss_curve, plot_decision_boundary


def main():
    # ── 1. Data ──
    print("Generating moons dataset...")
    X, y = make_moons(n_samples=800, noise=0.12, seed=42)

    # Train/test split (80/20)
    split = int(0.8 * X.shape[1])
    X_train, y_train = X[:, :split], y[:, :split]
    X_test, y_test = X[:, split:], y[:, split:]

    print(f"  Train: {X_train.shape[1]} samples")
    print(f"  Test:  {X_test.shape[1]} samples\n")

    # ── 2. Build Model ──
    model = MLP(
        loss=BinaryCrossEntropy(),
        optimizer=Adam(learning_rate=0.01),
        seed=42,
    )
    model.add(DenseLayer(2, 16, ReLU(), seed=1))
    model.add(DenseLayer(16, 8, ReLU(), seed=2))
    model.add(DenseLayer(8, 1, Sigmoid(), seed=3))

    model.summary()

    # ── 3. Train ──
    print("\nTraining...")
    history = model.fit(
        X_train, y_train,
        epochs=500,
        batch_size=32,
        val_split=0.15,
        early_stopping_patience=50,
        verbose=True,
        print_every=50,
    )

    # ── 4. Evaluate ──
    results = model.evaluate(X_test, y_test)
    print(f"\n{'='*40}")
    print(f"  Test Loss:     {results['loss']:.4f}")
    print(f"  Test Accuracy: {results['accuracy']*100:.1f}%")
    print(f"{'='*40}")

    # ── 5. Visualize ──
    plot_loss_curve(history, save_path="assets/loss_curve.png")
    plot_decision_boundary(
        model, X_test, y_test,
        title=f"Moons — Test Accuracy: {results['accuracy']*100:.1f}%",
        save_path="assets/decision_boundary.png",
    )

    print("\nPlots saved to assets/")
    return results["accuracy"]


if __name__ == "__main__":
    acc = main()
    assert acc > 0.85, f"Accuracy too low: {acc:.2%}"
    print("\n✓ All checks passed.")
