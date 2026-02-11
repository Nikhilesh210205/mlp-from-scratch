# 🧠 Multilayer Perceptron from First Principles

A **fully functional neural network** built entirely from scratch using only **NumPy** — no PyTorch, no TensorFlow, no autograd. Every component is derived and implemented manually from the underlying mathematics.

---

## Why This Exists

Frameworks like PyTorch abstract away the mechanics of neural networks behind autograd and pre-built layers. This project strips all of that away to implement every piece by hand:

- **Backpropagation** — derived from the calculus chain rule, not called from a library
- **Gradient descent variants** — SGD with momentum, Adam optimizer  
- **Weight initialization** — He and Xavier/Glorot schemes
- **Mini-batch training** — with shuffling, validation splits, and early stopping

The result: a modular, tested, and documented MLP library that achieves **98.8% accuracy** on non-linear classification tasks.

---

## Results

| Dataset | Architecture | Accuracy | 
|---|---|---|
| Classic XOR (4 pts) | 2→8→1 (Tanh/Sigmoid) | **100%** |
| Noisy XOR (400 pts) | 2→16→8→1 (ReLU/Sigmoid) | **100%** |
| Moons (800 pts) | 2→16→8→1 (ReLU/Sigmoid) | **98.8%** |

<p align="center">
  <img src="assets/decision_boundary.png" width="45%" />
  <img src="assets/loss_curve.png" width="45%" />
</p>

---

## Project Structure

```
mlp-from-scratch/
├── mlp/
│   ├── __init__.py          # Public API
│   ├── activations.py       # Sigmoid, ReLU, Tanh, Softmax
│   ├── losses.py            # BCE, MSE, Categorical CE
│   ├── layers.py            # Dense layer (forward + backward)
│   ├── optimizers.py        # SGD (with momentum), Adam
│   ├── network.py           # MLP class — training, prediction, evaluation
│   ├── datasets.py          # Synthetic data generators (moons, spirals, XOR)
│   └── viz.py               # Loss curves, decision boundaries
├── examples/
│   ├── binary_classification.py   # Moons dataset demo
│   └── xor_problem.py             # Classic + noisy XOR
├── tests/
│   └── test_mlp.py          # 19 unit tests including gradient checking
├── assets/                  # Generated plots
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
git clone https://github.com/bvsnikhilesh/mlp-from-scratch.git
cd mlp-from-scratch
pip install -r requirements.txt
```

### Train on the Moons Dataset

```python
from mlp import MLP, DenseLayer, ReLU, Sigmoid, BinaryCrossEntropy, Adam
from mlp.datasets import make_moons

# Generate data
X, y = make_moons(n_samples=800, noise=0.12)

# Build network
model = MLP(loss=BinaryCrossEntropy(), optimizer=Adam(learning_rate=0.01))
model.add(DenseLayer(2, 16, ReLU()))
model.add(DenseLayer(16, 8, ReLU()))
model.add(DenseLayer(8, 1, Sigmoid()))

# Train
model.fit(X, y, epochs=500, batch_size=32, val_split=0.15)

# Evaluate
print(model.evaluate(X, y))  # {'loss': 0.003, 'accuracy': 0.99}
```

### Run Examples

```bash
python examples/binary_classification.py
python examples/xor_problem.py
```

### Run Tests

```bash
python -m unittest tests.test_mlp -v
```

All 19 tests pass, including **numerical gradient verification** (finite differences vs. analytical backprop).

---

## Mathematical Foundation

### Forward Pass

Each layer computes:

$$z^{[l]} = W^{[l]} \cdot a^{[l-1]} + b^{[l]}$$
$$a^{[l]} = \sigma(z^{[l]})$$

### Backward Pass (Chain Rule)

Starting from the loss gradient, each layer computes:

$$dz^{[l]} = da^{[l]} \odot \sigma'(z^{[l]})$$
$$dW^{[l]} = dz^{[l]} \cdot (a^{[l-1]})^T$$
$$db^{[l]} = \sum dz^{[l]}$$
$$da^{[l-1]} = (W^{[l]})^T \cdot dz^{[l]}$$

### Activation Functions

| Function | Formula | Derivative |
|---|---|---|
| Sigmoid | $\sigma(z) = \frac{1}{1+e^{-z}}$ | $\sigma(z)(1-\sigma(z))$ |
| ReLU | $\max(0, z)$ | $\mathbb{1}(z > 0)$ |
| Tanh | $\frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $1 - \tanh^2(z)$ |

### Gradient Verification

Analytical gradients are verified against **numerical gradients** using central finite differences:

$$\frac{\partial L}{\partial w} \approx \frac{L(w + \epsilon) - L(w - \epsilon)}{2\epsilon}$$

---

## Features

- **Activations**: Sigmoid, ReLU, Tanh, Softmax (all with numerically stable implementations)
- **Losses**: Binary Cross-Entropy, Categorical Cross-Entropy, MSE
- **Optimizers**: SGD (with momentum), Adam (with bias correction)
- **Weight Init**: He (for ReLU), Xavier/Glorot (for Sigmoid/Tanh)
- **Training**: Mini-batch GD, train/val split, early stopping, loss history
- **Datasets**: Moons, Spirals, XOR, Concentric Circles

---

## Tech Stack

- **Python 3.10+**
- **NumPy** — vectorized matrix operations
- **Matplotlib** — visualization only (not used in core ML logic)

---

## License

MIT

---

*Built to understand neural networks at the level of linear algebra and calculus, not API calls.*
