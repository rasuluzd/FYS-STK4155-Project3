"""Tests of the five models on a small sample of the training images.

LLM-assisted
------------
Code level 3. Claude Code and Codex generated the structure of these model checks.
"""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

import data
from models import MODELS, inner_workings, make, n_parameters
from network import NeuralNetwork, one_hot
from optimizers import Adam, stochastic_gradient_descent


@pytest.fixture(scope="module")
def small():
    """LLM-assisted: Claude Code generated the structure of this fixture."""
    X, y = data.tuning_subset()
    return X[:1500], y[:1500], X[1500:2500], y[1500:2500]


@pytest.mark.parametrize("name", MODELS)
def test_every_model_learns_and_returns_probabilities(name, small):
    """LLM-assisted: Claude Code generated the structure of this test."""
    X, y, X_new, y_new = small
    model = make(name).fit(X, y)
    probabilities = model.predict_proba(X_new)
    assert probabilities.shape == (1000, 10)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert np.mean(model.predict(X_new) == y_new) > 0.6  # guessing gives 0.1


def test_parameter_counts(small):
    """LLM-assisted: Claude Code generated the structure of this test."""
    X, y, _, _ = small
    count = lambda name: n_parameters(make(name, epochs=1).fit(X[:200], y[:200]))
    assert count("logistic") == 784 * 10 + 10
    assert count("ffnn") == (784 * 256 + 256) + (256 * 128 + 128) + (128 * 10 + 10)
    assert count("cnn") == (16 * 9 + 16) + (32 * 16 * 9 + 32) + (1568 * 128 + 128) + (128 * 10 + 10)
    forest = make("forest", n_estimators=3).fit(X[:200], y[:200])
    assert n_parameters(forest) == sum(tree.tree_.node_count for tree in forest.estimators_)
    assert n_parameters(make("boosting", max_iter=2, early_stopping=False).fit(X[:200], y[:200])) > 0


def test_backpropagation_agrees_with_finite_differences():
    """LLM-assisted: Claude Code generated the structure of this test."""
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(8, 6)), one_hot(rng.integers(0, 3, 8), 3)
    net = NeuralNetwork([6, 5, 3], ["relu", "softmax"], cost="cross_entropy", penalty="l2", seed=1)
    numerical = np.zeros_like(net.theta)
    for i in range(net.theta.size):
        step = np.zeros_like(net.theta)
        step[i] = 1e-6
        numerical[i] = (net.cost(net.theta + step, X, Y, 0.01) - net.cost(net.theta - step, X, Y, 0.01)) / 2e-6
    assert np.allclose(net.gradient(net.theta, X, Y, 0.01), numerical, atol=1e-7)


def test_own_logistic_regression_agrees_with_scikit_learn(small):
    """LLM-assisted: Claude Code generated the structure of this test and Codex revised it."""
    X, y, X_new, _ = small
    lam = 1e-3  # own cost: mean cross entropy + lam*||W||^2, which is C = 1/(2*lam*n) in scikit-learn
    # Compare the same objective at convergence. A fixed Adam step can oscillate near the minimum.
    net = NeuralNetwork([784, 10], ["softmax"], cost="cross_entropy", penalty="l2",
                        penalize_biases=False, seed=2026)
    steps = 3600
    theta, info = stochastic_gradient_descent(
        net.gradient, X, one_hot(y), lam, net.theta, Adam(0.02), steps, len(X),
        schedule=lambda t: 0.02 * (1 - t / steps), seed=2026)
    assert not info["diverged"]
    assert np.max(np.abs(net.gradient(theta, X, one_hot(y), lam))) < 1e-4
    probabilities = net.predict(X_new, theta)
    library = LogisticRegression(C=1 / (2 * lam * len(X)), tol=1e-10, max_iter=5000).fit(X, y)
    assert np.mean(probabilities.argmax(axis=1) == library.predict(X_new)) > 0.99
    assert np.max(np.abs(probabilities - library.predict_proba(X_new))) < 0.05


def test_convolutional_network_is_reproducible_from_its_seed(small):
    """LLM-assisted: Claude Code generated the structure of this test."""
    X, y, X_new, _ = small
    first = make("cnn", epochs=1).fit(X[:300], y[:300]).predict_proba(X_new[:50])
    second = make("cnn", epochs=1).fit(X[:300], y[:300]).predict_proba(X_new[:50])
    assert np.allclose(first, second, atol=1e-5)


def test_inner_workings_have_picture_shapes(small):
    """LLM-assisted: Claude Code generated the structure of this test."""
    X, y, _, _ = small
    assert inner_workings(make("logistic", epochs=1).fit(X[:200], y[:200]), X[:2])["weights"].shape == (10, 784)
    assert inner_workings(make("forest", n_estimators=3).fit(X[:200], y[:200]), X[:2])["importances"].shape == (784,)
    cnn = inner_workings(make("cnn", epochs=1).fit(X[:200], y[:200]), X[:2])
    assert cnn["filters"].shape == (16, 3, 3) and cnn["feature_maps"].shape == (2, 16, 28, 28)


def test_failed_training_is_reported():
    """A huge first step trips the optimiser's divergence limit.

    LLM-assisted: Codex generated the structure of this test.
    """
    X = np.eye(10)
    with pytest.raises(FloatingPointError, match="diverged"):
        make("logistic", epochs=1, gamma=1e14).fit(X, np.arange(10))


@pytest.mark.parametrize("name", ["ffnn", "cnn"])
def test_nonfinite_inputs_cannot_silently_predict_class_zero(name):
    """A row of NaNs must raise an error instead of returning a class.

    LLM-assisted: Codex generated the structure of this test.
    """
    X = np.ones((10, 784))
    model = make(name, epochs=1).fit(X, np.arange(10))
    with pytest.raises(FloatingPointError, match="Non-finite"):
        model.predict(np.full((1, 784), np.nan))
