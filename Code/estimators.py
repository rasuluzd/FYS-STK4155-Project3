"""
The neural network wrapped as scikit-learn estimators.

GridSearchCV clones this classifier for each fold. The network is in network.py.

Optimizer names: "gd" is plain gradient descent on all the samples at once, "sgd" the same update
rule on minibatches, and "rmsprop" and "adam" the adaptive rules on minibatches.

LLM-assisted
------------
Tool: Claude Code and Codex (October-December 2026)
Code level: 2 (snippet)
Role: Suggested the wrapper-method structure for the scikit-learn interface.
Modifications: I wrote the wrapper methods, the estimator interface and the fitting and
prediction rules, and tested them in tests/test_models.py.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from network import NeuralNetwork, one_hot, train
from optimizers import GD, Adam, RMSprop

UPDATE_RULES = {"gd": GD, "sgd": GD, "rmsprop": RMSprop, "adam": Adam}


def update_rule(optimizer, gamma, batch_size, n_samples):
    """The update rule of project 1 and the batch size that goes with an optimizer name.

    LLM-assisted: Tool: Claude Code. Role: suggested the optimizer mapping and batch size.
    Modifications: I wrote and tested the function; Codex refactored it.
    """
    rule = UPDATE_RULES[optimizer](gamma)
    batch = n_samples if optimizer == "gd" else batch_size
    return rule, batch


class NeuralNetClassifier(ClassifierMixin, BaseEstimator):
    """Classification network: softmax output and cross entropy. hidden=() is logistic regression.

    LLM-assisted: Tool: Claude Code. Role: suggested the wrapper-method structure.
    Modifications: I wrote the class and the interface.
    """

    def __init__(self, hidden=(128,), activation="relu", optimizer="adam", gamma=1e-3, penalty=None,
                 lam=0.0, penalize_biases=True, epochs=20, batch_size=128, init="auto", seed=2026):
        """Store the hyperparameters under their own names, as scikit-learn requires.

        LLM-assisted: Tool: Claude Code. Role: suggested storing the hyperparameters under their own names.
        Modifications: I wrote this method.
        """
        self.hidden = hidden
        self.activation = activation
        self.optimizer = optimizer
        self.gamma = gamma
        self.penalty = penalty
        self.lam = lam
        self.penalize_biases = penalize_biases
        self.epochs = epochs
        self.batch_size = batch_size
        self.init = init
        self.seed = seed

    def fit(self, X, y, on_epoch=None):
        """Build the network from the seed and train it on integer labels.

        LLM-assisted: Tool: Codex. Role: suggested the label encoding and the divergence check.
        Modifications: I wrote this method.
        """
        self.classes_ = np.unique(y)
        sizes = [X.shape[1], *self.hidden, len(self.classes_)]
        activations = [self.activation] * len(self.hidden) + ["softmax"]
        self.net_ = NeuralNetwork(sizes, activations, cost="cross_entropy", penalty=self.penalty,
                                  penalize_biases=self.penalize_biases, init=self.init, seed=self.seed)
        rule, batch = update_rule(self.optimizer, self.gamma, self.batch_size, len(X))
        labels = np.searchsorted(self.classes_, y)
        targets = one_hot(labels, len(self.classes_))
        info = train(self.net_, X, targets, rule, self.epochs, batch, self.lam, self.seed, on_epoch)
        if info["diverged"]:
            raise FloatingPointError(f"Training diverged after {info['updates']} updates")
        return self

    def predict_proba(self, X, theta=None):
        """Class probabilities, one row per sample.

        LLM-assisted: Tool: Claude Code. Role: suggested the wrapper and the finite check.
        Modifications: I wrote this method; Codex revised it.
        """
        probabilities = self.net_.predict(X, theta)
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("Non-finite class probabilities")
        return probabilities

    def predict(self, X, theta=None):
        """The most probable class of each sample.

        LLM-assisted: Tool: Claude Code. Role: suggested the argmax wrapper.
        Modifications: I wrote this method.
        """
        return self.classes_[np.argmax(self.predict_proba(X, theta), axis=1)]
