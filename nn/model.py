"""A 2-hidden-layer MLP written with NumPy only.

Architecture:  784 -> Linear -> ReLU -> Linear -> ReLU -> Linear -> 10 logits
Loss:          softmax + cross-entropy, averaged over the batch

Notation (matches docs/derivations.tex):
    B   batch size
    X   layer input,           shape (B, in)
    U   pre-activation,        shape (B, out)    U = X W + b
    A   activation,            shape (B, out)    A = ReLU(U)
    Z   logits (last layer),   shape (B, 10)
    P   softmax probabilities, shape (B, 10)
    Y   one-hot labels,        shape (B, 10)
    dV  means dL/dV for any array V (same shape as V)
"""

import numpy as np

from nn.data import one_hot


class Linear:
    """Fully connected layer: U = X W + b."""

    def __init__(self, in_features, out_features, rng, init="he"):
        if init == "he":
            # He initialization: W ~ Normal(0, std^2) with std = sqrt(2 / fan_in).
            # This keeps the variance of the activations roughly constant from layer
            # to layer when the next layer is ReLU (ReLU zeros out about half the units).
            std = np.sqrt(2.0 / in_features)
            self.W = rng.normal(0.0, std, size=(in_features, out_features))  # (in, out)
        elif init == "zeros":
            # All-zero weights: used only to show why this fails (experiment 3).
            self.W = np.zeros((in_features, out_features))
        else:
            raise ValueError(f"unknown init: {init}")
        self.b = np.zeros(out_features)                                       # (out,)

        # Gradients, filled in by backward()
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

        self.X = None  # input saved by forward(), needed for dW

    def forward(self, X):
        self.X = X                       # save for backward: dW = X^T dU
        return X @ self.W + self.b       # (B, in) @ (in, out) + (out,) -> (B, out)

    def backward(self, dU):
        # dU already contains the 1/B factor from the loss, so no division here.
        self.dW = self.X.T @ dU          # dW = X^T dU                (in, B) @ (B, out) -> (in, out)
        self.db = dU.sum(axis=0)         # db = sum of dU over batch   (B, out) -> (out,)
        dX = dU @ self.W.T               # dX = dU W^T                (B, out) @ (out, in) -> (B, in)
        return dX


class ReLU:
    """Element-wise ReLU: A = max(0, U)."""

    def __init__(self):
        self.mask = None  # where U > 0, saved by forward()

    def forward(self, U):
        self.mask = U > 0                # 1[U > 0], boolean array (B, out)
        return U * self.mask             # max(0, U)

    def backward(self, dA):
        dU = dA * self.mask              # dU = dA * 1[U > 0]   (element-wise)
        return dU


class Dropout:
    """Inverted dropout.

    Training: each unit is kept with probability 1 - p and zeroed otherwise; kept
    units are scaled by 1 / (1 - p) so the expected value of every activation is
    unchanged. Evaluation: does nothing, so no rescaling is needed at test time.
    """

    def __init__(self, p, rng):
        self.p = p              # probability of dropping a unit
        self.rng = rng
        self.training = True    # switched by Model.set_training()
        self.mask = None        # 0 or 1/(1-p) per unit, saved by forward()

    def forward(self, A):
        if not self.training:
            self.mask = None
            return A
        keep = self.rng.random(A.shape) >= self.p          # True with probability 1 - p
        self.mask = keep / (1.0 - self.p)                   # 0 or 1/(1-p)
        return A * self.mask

    def backward(self, dOut):
        if self.mask is None:
            return dOut
        return dOut * self.mask          # dA = dOut * mask   (same units dropped, same scale)


class SoftmaxCrossEntropy:
    """Softmax followed by mean cross-entropy loss, combined into one layer.

    Combining them gives the simple gradient P - Y and lets us compute
    log-probabilities stably without ever taking log(0).
    """

    def __init__(self):
        self.P = None  # probabilities, saved by forward()
        self.y = None  # integer labels, saved by forward()

    def forward(self, Z, y):
        """Z: logits (B, 10). y: integer labels (B,). Returns the scalar mean loss."""
        # Stable softmax: subtracting the row max changes nothing mathematically
        # but makes the largest exponent e^0 = 1, so np.exp cannot overflow.
        Z_shifted = Z - Z.max(axis=1, keepdims=True)          # (B, 10)
        exp_Z = np.exp(Z_shifted)                              # (B, 10)
        sum_exp = exp_Z.sum(axis=1, keepdims=True)             # (B, 1)
        self.P = exp_Z / sum_exp                               # p_k = e^{z_k} / S
        self.y = y

        # log p_k = z_k - log S   (computed directly, so no log(0) even if p_k underflows to 0)
        log_P = Z_shifted - np.log(sum_exp)                    # (B, 10)
        B = len(y)
        # L = -(1/B) * sum_n log p_{n, true class}   (one-hot Y keeps only the true class)
        return -log_P[np.arange(B), y].mean()

    def backward(self):
        B = len(self.y)
        Y = one_hot(self.y, num_classes=self.P.shape[1])       # (B, 10)
        dZ = (self.P - Y) / B            # dL/dZ = (P - Y) / B
        return dZ


class Model:
    """784 -> H1 -> ReLU -> H2 -> ReLU -> 10, trained with softmax cross-entropy.

    Options (defaults give the plain network):
        init:    "he" or "zeros" weight initialization
        l2:      lambda for the L2 penalty (lambda/2) * sum ||W||^2 (biases not penalized)
        dropout: drop probability p for a Dropout layer after each hidden ReLU (0 = none)
    """

    def __init__(self, rng, input_dim=784, hidden1=256, hidden2=128, num_classes=10,
                 init="he", l2=0.0, dropout=0.0):
        self.layers = [Linear(input_dim, hidden1, rng, init), ReLU()]
        if dropout > 0:
            self.layers.append(Dropout(dropout, rng))
        self.layers += [Linear(hidden1, hidden2, rng, init), ReLU()]
        if dropout > 0:
            self.layers.append(Dropout(dropout, rng))
        self.layers.append(Linear(hidden2, num_classes, rng, init))

        self.loss_layer = SoftmaxCrossEntropy()
        self.l2 = l2

    def set_training(self, training):
        """Dropout is active only while training; call set_training(False) to evaluate."""
        for layer in self.layers:
            if isinstance(layer, Dropout):
                layer.training = training

    def forward(self, X):
        """Return logits (B, 10). Each layer saves what its backward() needs."""
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def loss(self, X, y):
        """Forward pass through the network and the loss. Returns the scalar loss.

        With l2 > 0 this is the training objective: data loss + (lambda/2) * sum ||W||^2.
        """
        logits = self.forward(X)
        loss = self.loss_layer.forward(logits, y)
        if self.l2 > 0:
            weights = [layer.W for layer in self.layers if isinstance(layer, Linear)]
            loss += 0.5 * self.l2 * sum(np.sum(W ** 2) for W in weights)
        return loss

    def backward(self):
        """Backpropagate from the loss to every layer. Call after loss()."""
        grad = self.loss_layer.backward()        # dZ = (P - Y) / B
        for layer in reversed(self.layers):      # last layer first
            grad = layer.backward(grad)          # each layer turns d(output) into d(input)
        if self.l2 > 0:
            for layer in self.layers:
                if isinstance(layer, Linear):
                    layer.dW = layer.dW + self.l2 * layer.W   # d/dW (lambda/2)||W||^2 = lambda W

    def parameters(self):
        """List of (name, param, grad) for every weight and bias.

        `param` is the actual array inside the layer, so an optimizer that
        changes it in place (param -= ...) updates the model. Call this after
        backward(), because backward() creates new gradient arrays.
        """
        linear_layers = [layer for layer in self.layers if isinstance(layer, Linear)]
        params = []
        for i, layer in enumerate(linear_layers, start=1):   # names fc1, fc2, fc3
            params.append((f"fc{i}.W", layer.W, layer.dW))
            params.append((f"fc{i}.b", layer.b, layer.db))
        return params

    def predict(self, X):
        """Predicted class ids (B,): the index of the largest logit. Turns dropout off."""
        self.set_training(False)
        return self.forward(X).argmax(axis=1)
