"""
Unit Tests for MLP from First Principles.

Tests cover:
    - Activation functions (forward + backward correctness)
    - Loss functions (value + gradient)
    - Layer forward/backward shapes and gradient computation
    - End-to-end training convergence
    - Numerical gradient checking
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import unittest

from mlp.activations import Sigmoid, ReLU, Tanh, Softmax
from mlp.losses import BinaryCrossEntropy, MeanSquaredError, CategoricalCrossEntropy
from mlp.layers import DenseLayer
from mlp.network import MLP
from mlp.optimizers import SGD, Adam


class TestActivations(unittest.TestCase):

    def test_sigmoid_output_range(self):
        sig = Sigmoid()
        z = np.array([[-10, -1, 0, 1, 10]])
        a = sig.forward(z)
        self.assertTrue(np.all(a > 0) and np.all(a < 1))

    def test_sigmoid_known_values(self):
        sig = Sigmoid()
        a = sig.forward(np.array([[0.0]]))
        self.assertAlmostEqual(a[0, 0], 0.5, places=5)

    def test_sigmoid_backward_shape(self):
        sig = Sigmoid()
        z = np.random.randn(3, 5)
        a = sig.forward(z)
        da = np.ones_like(a)
        dz = sig.backward(da)
        self.assertEqual(dz.shape, z.shape)

    def test_relu_forward(self):
        relu = ReLU()
        z = np.array([[-2, -1, 0, 1, 2]])
        a = relu.forward(z)
        np.testing.assert_array_equal(a, [[0, 0, 0, 1, 2]])

    def test_relu_backward(self):
        relu = ReLU()
        z = np.array([[-1.0, 2.0, 0.0, 3.0]])
        relu.forward(z)
        da = np.ones_like(z)
        dz = relu.backward(da)
        np.testing.assert_array_equal(dz, [[0, 1, 0, 1]])

    def test_tanh_output_range(self):
        tanh = Tanh()
        z = np.random.randn(1, 100) * 10
        a = tanh.forward(z)
        self.assertTrue(np.all(a >= -1) and np.all(a <= 1))

    def test_softmax_sums_to_one(self):
        sm = Softmax()
        z = np.random.randn(4, 3)
        a = sm.forward(z)
        sums = np.sum(a, axis=0)
        np.testing.assert_array_almost_equal(sums, np.ones(3))


class TestLosses(unittest.TestCase):

    def test_bce_perfect_prediction(self):
        bce = BinaryCrossEntropy()
        y_true = np.array([[1, 0, 1]])
        y_pred = np.array([[0.999, 0.001, 0.999]])
        loss = bce.forward(y_pred, y_true)
        self.assertAlmostEqual(loss, 0.0, places=2)

    def test_bce_gradient_shape(self):
        bce = BinaryCrossEntropy()
        y_pred = np.array([[0.7, 0.3]])
        y_true = np.array([[1.0, 0.0]])
        grad = bce.backward(y_pred, y_true)
        self.assertEqual(grad.shape, y_pred.shape)

    def test_mse_zero_loss(self):
        mse = MeanSquaredError()
        y = np.array([[1.0, 2.0, 3.0]])
        loss = mse.forward(y, y)
        self.assertAlmostEqual(loss, 0.0)

    def test_mse_gradient(self):
        mse = MeanSquaredError()
        y_pred = np.array([[3.0]])
        y_true = np.array([[1.0]])
        grad = mse.backward(y_pred, y_true)
        self.assertAlmostEqual(grad[0, 0], 2.0)


class TestDenseLayer(unittest.TestCase):

    def test_forward_shape(self):
        layer = DenseLayer(3, 5, ReLU(), seed=42)
        X = np.random.randn(3, 10)
        out = layer.forward(X)
        self.assertEqual(out.shape, (5, 10))

    def test_backward_shape(self):
        layer = DenseLayer(3, 5, ReLU(), seed=42)
        X = np.random.randn(3, 10)
        out = layer.forward(X)
        da = np.ones_like(out)
        da_prev = layer.backward(da)
        self.assertEqual(da_prev.shape, (3, 10))
        self.assertEqual(layer.dW.shape, (5, 3))
        self.assertEqual(layer.db.shape, (5, 1))

    def test_numerical_gradient_check(self):
        """Verify analytical gradients match numerical gradients."""
        np.random.seed(42)
        layer = DenseLayer(2, 3, Sigmoid(), seed=42)
        X = np.random.randn(2, 4)
        loss_fn = MeanSquaredError()
        y_true = np.random.randn(3, 4)

        y_pred = layer.forward(X)
        da = loss_fn.backward(y_pred, y_true)
        layer.backward(da)
        analytical_dW = layer.dW.copy()

        eps = 1e-5
        numerical_dW = np.zeros_like(layer.W)

        for i in range(layer.W.shape[0]):
            for j in range(layer.W.shape[1]):
                layer.W[i, j] += eps
                y_plus = layer.forward(X)
                loss_plus = loss_fn.forward(y_plus, y_true)

                layer.W[i, j] -= 2 * eps
                y_minus = layer.forward(X)
                loss_minus = loss_fn.forward(y_minus, y_true)

                numerical_dW[i, j] = (loss_plus - loss_minus) / (2 * eps)
                layer.W[i, j] += eps

        np.testing.assert_array_almost_equal(
            analytical_dW, numerical_dW, decimal=5,
            err_msg="Analytical vs numerical gradient mismatch!"
        )


class TestMLP(unittest.TestCase):

    def test_xor_convergence(self):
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

        model.fit(X, y, epochs=2000, verbose=False)
        results = model.evaluate(X, y)
        self.assertEqual(results["accuracy"], 1.0)

    def test_predict_shape(self):
        model = MLP(loss=BinaryCrossEntropy(), seed=42)
        model.add(DenseLayer(3, 4, ReLU(), seed=1))
        model.add(DenseLayer(4, 1, Sigmoid(), seed=2))

        X = np.random.randn(3, 10)
        pred = model.predict(X)
        self.assertEqual(pred.shape, (1, 10))

    def test_training_loss_decreases(self):
        X = np.random.randn(2, 100)
        y = (X[0:1] + X[1:2] > 0).astype(float)

        model = MLP(
            loss=BinaryCrossEntropy(),
            optimizer=Adam(learning_rate=0.01),
            seed=42,
        )
        model.add(DenseLayer(2, 8, ReLU(), seed=1))
        model.add(DenseLayer(8, 1, Sigmoid(), seed=2))

        history = model.fit(X, y, epochs=200, verbose=False)

        early = np.mean(history["train_loss"][:10])
        late = np.mean(history["train_loss"][-10:])
        self.assertGreater(early, late)


class TestOptimizers(unittest.TestCase):

    def test_sgd_updates_weights(self):
        layer = DenseLayer(2, 3, ReLU(), seed=42)
        W_before = layer.W.copy()
        layer.dW = np.ones_like(layer.W) * 0.1
        layer.db = np.ones_like(layer.b) * 0.1

        opt = SGD(learning_rate=0.5)
        opt.initialize([layer])
        opt.step([layer])
        self.assertFalse(np.allclose(layer.W, W_before))

    def test_adam_updates_weights(self):
        layer = DenseLayer(2, 3, ReLU(), seed=42)
        W_before = layer.W.copy()
        layer.dW = np.ones_like(layer.W) * 0.1
        layer.db = np.ones_like(layer.b) * 0.1

        opt = Adam(learning_rate=0.01)
        opt.initialize([layer])
        opt.step([layer])
        self.assertFalse(np.allclose(layer.W, W_before))


if __name__ == "__main__":
    unittest.main(verbosity=2)
