"""Optimizers for the NumPy classifiers. Each rule returns a step to subtract.

LLM-assisted
------------
Code level 3. Claude Code supplied the class structure and the training loop; the update
formulas are the author's. Tested in tests/test_models.py.
"""

import numpy as np


class GD:
    """Plain gradient descent (book 4.3; week37 Exercise 4)."""

    name = "Plain GD"

    def __init__(self, eta):
        """Store the base learning rate; drivers may supply a scheduled rate to update.

        LLM-assisted: Claude Code wrote this function.
        """
        self.eta = eta

    def reset(self, n_params):
        """Do nothing: plain GD has no accumulated state to clear.

        LLM-assisted: Claude Code wrote this function.
        """
        pass

    def update(self, g, eta):
        """Return eta times the gradient; the driver subtracts this step from theta."""
        return eta * g


class RMSprop(GD):
    """Exponential squared-gradient memory (book 4.10; week38 Exercise 2)."""

    name = "RMSprop"

    def __init__(self, eta, rho=0.99, delta=1e-8):
        """Store eta, the squared-gradient memory rho, and the denominator offset.

        LLM-assisted: Claude Code wrote this function.
        """
        self.eta, self.rho, self.delta = eta, rho, delta

    def reset(self, n_params):
        """Clear the moving squared-gradient average for a new run.

        LLM-assisted: Claude Code wrote this function.
        """
        self.s = np.zeros(n_params)

    def update(self, g, eta):
        """Update the moving average and return the coordinatewise scaled step."""
        self.s = self.rho * self.s + (1.0 - self.rho) * g * g
        return eta * g / (self.delta + np.sqrt(self.s))


class Adam(GD):
    """Bias-corrected first and second moments (book 4.11; week38 Exercise 2)."""

    name = "Adam"

    def __init__(self, eta, beta1=0.9, beta2=0.999, delta=1e-8):
        """Store the two moment weights, base step and denominator offset.

        LLM-assisted: Claude Code wrote this function.
        """
        self.eta, self.beta1, self.beta2, self.delta = eta, beta1, beta2, delta

    def reset(self, n_params):
        """Clear both moments and reset the bias-correction update counter.

        LLM-assisted: Claude Code wrote this function.
        """
        self.m = np.zeros(n_params)
        self.v = np.zeros(n_params)
        self.t = 0

    def update(self, g, eta):
        """Update both moments, correct their zero-initialization bias, then form a step."""
        self.t += 1
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * g
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * g * g
        m_hat = self.m / (1.0 - self.beta1**self.t)
        v_hat = self.v / (1.0 - self.beta2**self.t)
        return eta * m_hat / (np.sqrt(v_hat) + self.delta)


def stochastic_gradient_descent(grad_fn, X, y, lam, theta0, optimizer, n_epochs, batch_size,
                                schedule=None, seed=None,
                                callback=None):
    """Mini-batch SGD: reshuffle every epoch and apply the update rule to each batch.

    The data term is averaged over the actual batch size and the optimizer state persists
    across epochs; schedule(t) gives the rate at update t. Returns theta and a dict with the
    callback history and the number of updates.

    LLM-assisted: Claude Code supplied the training loop.
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    m = int(np.ceil(n / batch_size))
    theta = np.array(theta0, dtype=float)
    optimizer.reset(theta.size)
    history = []
    diverged = False
    t = 0
    for epoch in range(n_epochs):
        perm = rng.permutation(n)
        for i in range(m):
            idx = perm[i * batch_size:(i + 1) * batch_size]
            eta = optimizer.eta if schedule is None else schedule(t)
            g = grad_fn(theta, X[idx], y[idx], lam)
            theta = theta - optimizer.update(g, eta)
            t += 1
        if not np.all(np.isfinite(theta)) or np.abs(theta).max() > 1e12:
            diverged = True
            break
        if callback is not None:
            history.append(callback(theta))
    return theta, {"history": np.array(history), "updates": t,
                   "diverged": diverged}
