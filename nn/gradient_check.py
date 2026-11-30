"""Numerical gradient check: compare backprop gradients to centered finite differences.

For every single weight and bias w:
    numerical dL/dw  ~=  ( L(w + eps) - L(w - eps) ) / (2 * eps)

The centered difference has error O(eps^2), much smaller than the one-sided
(L(w + eps) - L(w)) / eps, whose error is O(eps).

We use a tiny network and a tiny batch, in float64, because every entry needs
two full forward passes, and float32 round-off would swamp differences this small.

Run from the project root:  python -m nn.gradient_check
"""

import os

import numpy as np

from nn.data import load_fashion_mnist
from nn.model import Linear, Model

SEED = 0
BATCH_SIZE = 8
HIDDEN1, HIDDEN2 = 16, 12
EPS = 1e-5
PASS_THRESHOLD = 1e-6  # relative errors below this mean the gradients agree

RESULTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "gradient_check.txt"
)


def numerical_gradient(model, X, y, param, eps=EPS):
    """Centered finite-difference gradient of the loss w.r.t. one parameter array.

    `param` is the actual array inside the model, so changing an entry changes
    the model. Every entry is restored to its original value afterwards.
    """
    grad = np.zeros_like(param)
    for idx in np.ndindex(param.shape):        # every index, e.g. (0, 0), (0, 1), ...
        original = param[idx]

        param[idx] = original + eps
        loss_plus = model.loss(X, y)           # L(w + eps)

        param[idx] = original - eps
        loss_minus = model.loss(X, y)          # L(w - eps)

        param[idx] = original                  # restore
        grad[idx] = (loss_plus - loss_minus) / (2 * eps)
    return grad


def relative_error(a, b):
    """||a - b|| / (||a|| + ||b||), a scale-free measure of how different two arrays are.

    Dividing by the sizes makes the number comparable across parameters whose
    gradients are large or small. The max(..., 1e-12) avoids 0/0 when both are zero.
    """
    return np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), 1e-12)


def closest_to_relu_kink(model, X):
    """Smallest |U| over all hidden pre-activations (inputs to a ReLU).

    ReLU has a kink at 0. If some |U| < eps, nudging a weight by eps could
    cross the kink and make the finite difference inaccurate there.
    """
    smallest = np.inf
    out = X
    for i, layer in enumerate(model.layers):
        out = layer.forward(out)
        is_last = i == len(model.layers) - 1
        if isinstance(layer, Linear) and not is_last:   # output feeds a ReLU
            smallest = min(smallest, np.abs(out).min())
    return smallest


def run_gradient_check():
    rng = np.random.default_rng(SEED)

    (X_train, y_train), _, _ = load_fashion_mnist()
    X = X_train[:BATCH_SIZE].astype(np.float64)   # real images, cast to float64
    y = y_train[:BATCH_SIZE]

    model = Model(rng, hidden1=HIDDEN1, hidden2=HIDDEN2)

    # 1. Analytic gradients from backprop (copied, since later forward passes reuse the layers)
    loss = model.loss(X, y)
    model.backward()
    analytic = {name: grad.copy() for name, _, grad in model.parameters()}

    # 2. Numerical gradient for every entry of every parameter, and compare
    rows = []
    for name, param, _ in model.parameters():
        numeric = numerical_gradient(model, X, y, param)
        rows.append({
            "name": name,
            "shape": str(param.shape),
            "count": param.size,
            "norm": np.linalg.norm(analytic[name]),
            "max_diff": np.abs(numeric - analytic[name]).max(),
            "rel_err": relative_error(numeric, analytic[name]),
        })

    # 3. Build the report table
    lines = [
        "Gradient check: backprop vs centered finite differences",
        f"network 784-{HIDDEN1}-{HIDDEN2}-10 | batch {BATCH_SIZE} real Fashion-MNIST images | "
        f"float64 | eps = {EPS:g} | seed {SEED}",
        f"loss at check point: {loss:.6f}",
        f"smallest |pre-activation| at a ReLU: {closest_to_relu_kink(model, X):.2e} "
        f"(kink crossings possible only if < eps)",
        "",
        f"{'param':<7} {'shape':<10} {'entries':>8} {'||analytic||':>13} "
        f"{'max |diff|':>11} {'rel. error':>11}  result",
        "-" * 75,
    ]
    for r in rows:
        result = "PASS" if r["rel_err"] < PASS_THRESHOLD else "FAIL"
        lines.append(
            f"{r['name']:<7} {r['shape']:<10} {r['count']:>8} {r['norm']:>13.4e} "
            f"{r['max_diff']:>11.2e} {r['rel_err']:>11.2e}  {result}"
        )
    lines.append("-" * 75)
    total = sum(r["count"] for r in rows)
    worst = max(r["rel_err"] for r in rows)
    lines.append(f"checked {total} parameters | worst relative error {worst:.2e} "
                 f"(pass threshold {PASS_THRESHOLD:g})")
    return "\n".join(lines)


if __name__ == "__main__":
    report = run_gradient_check()
    print(report)
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        f.write(report + "\n")
    print(f"\nsaved to {RESULTS_PATH}")
