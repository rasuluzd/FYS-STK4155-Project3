"""
A small convolutional network in PyTorch, wrapped as a scikit-learn estimator.

    image 1x28x28
    -> 16 filters 3x3, ReLU, max-pool 2x2   (16x14x14)
    -> 32 filters 3x3, ReLU, max-pool 2x2   (32x7x7)
    -> flatten (1568), dropout
    -> dense 128, ReLU -> dense 10 (softmax inside the cross-entropy loss)

It has 206 922 parameters, about as many as the 784-256-128-10 feed-forward network
(235 146). Other differences include the choice of regularization and numerical precision.
The wrapper takes the same flat rows of 784 pixels as the other models and reshapes them itself.

LLM-assisted
------------
Code level 4. Claude Code wrote this module and Codex revised it. Tested in tests/test_models.py.
"""

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from torch import nn


def cnn(n_classes, dropout):
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Dropout(dropout),
        nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, n_classes),
    )


def fit_batches(model, images, labels, lr, epochs, batch_size, on_epoch=None):
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, fused=images.is_cuda)
    loss = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(images), device=images.device).split(batch_size):
            optimizer.zero_grad()
            loss(model(images[batch]), labels[batch]).backward()
            optimizer.step()
        if on_epoch is not None:
            on_epoch()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("Non-finite network parameters after training")


class ConvNetClassifier(ClassifierMixin, BaseEstimator):
    """Convolutional network trained with Adam on the cross entropy."""

    def __init__(self, lr=1e-3, dropout=0.25, epochs=10, batch_size=128, seed=2026):
        """LLM-assisted: Claude Code wrote this function."""
        self.lr = lr
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

    def _images(self, X):
        """Rows of 784 pixels to a tensor of shape (n, 1, 28, 28).

        LLM-assisted: Claude Code wrote this function.
        """
        return torch.as_tensor(np.asarray(X), dtype=torch.float32).reshape(-1, 1, 28, 28)

    def fit(self, X, y, on_epoch=None):
        """Train from the seed; on_epoch() is called after every epoch.

        LLM-assisted: Claude Code wrote this function and Codex revised it.
        """
        torch.manual_seed(self.seed)  # fixes the initial weights, the dropout masks and the batches
        self.classes_ = np.unique(y)
        self.net_ = cnn(len(self.classes_), self.dropout)
        images = self._images(X)
        labels = torch.as_tensor(np.searchsorted(self.classes_, y))
        fit_batches(self.net_, images, labels, self.lr, self.epochs, self.batch_size, on_epoch)
        return self

    def predict_proba(self, X):
        """Class probabilities, one row per sample.

        LLM-assisted: Claude Code wrote this function and Codex revised it.
        """
        self.net_.eval()  # dropout off
        with torch.no_grad():
            parts = [self.net_(chunk).softmax(dim=1) for chunk in self._images(X).split(2000)]
        probabilities = torch.cat(parts).numpy().astype(float)
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("Non-finite class probabilities")
        return probabilities

    def predict(self, X):
        """The most probable class of each sample.

        LLM-assisted: Claude Code wrote this function.
        """
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def first_layer(self, X):
        """The 16 filters of the first layer and the 16 feature maps they give for the images X.

        LLM-assisted: Claude Code wrote this function.
        """
        convolution, relu = self.net_[0], self.net_[1]
        with torch.no_grad():
            maps = relu(convolution(self._images(X)))
        return convolution.weight[:, 0].detach().numpy(), maps.numpy()
