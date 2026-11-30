"""Optimizers: plain mini-batch SGD and Adam.

Both have the same interface:
    optimizer.step(model.parameters())
where model.parameters() is a list of (name, param, grad) tuples. Each step
changes `param` IN PLACE (param -= ...), so the model's own arrays are updated.
"""

import numpy as np


class SGD:
    """Mini-batch stochastic gradient descent:  w <- w - lr * g"""

    def __init__(self, lr=0.1):
        self.lr = lr

    def step(self, params):
        for name, param, grad in params:
            param -= self.lr * grad              # w = w - lr * dL/dw


class Adam:
    """Adam (Kingma & Ba, 2015): momentum plus a per-parameter adaptive step size.

    For each parameter, with gradient g at step t:
        m = beta1 * m + (1 - beta1) * g          running mean of g       (momentum)
        v = beta2 * v + (1 - beta2) * g^2        running mean of g^2     (gradient scale)
        m_hat = m / (1 - beta1^t)                bias correction (m, v start at 0)
        v_hat = v / (1 - beta2^t)
        w = w - lr * m_hat / (sqrt(v_hat) + eps)
    """

    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0     # number of steps taken so far
        self.m = {}    # first moment per parameter name
        self.v = {}    # second moment per parameter name

    def step(self, params):
        self.t += 1
        for name, param, grad in params:
            if name not in self.m:                        # first step: start at zero
                self.m[name] = np.zeros_like(param)
                self.v[name] = np.zeros_like(param)

            self.m[name] = self.beta1 * self.m[name] + (1 - self.beta1) * grad        # m = b1 m + (1-b1) g
            self.v[name] = self.beta2 * self.v[name] + (1 - self.beta2) * grad ** 2   # v = b2 v + (1-b2) g^2

            m_hat = self.m[name] / (1 - self.beta1 ** self.t)                          # m_hat = m / (1 - b1^t)
            v_hat = self.v[name] / (1 - self.beta2 ** self.t)                          # v_hat = v / (1 - b2^t)

            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)                     # w = w - lr m_hat / (sqrt(v_hat) + eps)
