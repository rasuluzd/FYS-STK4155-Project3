"""Tests of the layout study.

LLM-assisted
------------
Code level 3. Codex generated the structure of these layout checks.
"""

import numpy as np
import pytest
import torch

import data
import layouts
from network import NeuralNetwork


def test_patch_order_moves_whole_tiles_without_rotation():
    """Compare with ordinary array slices on a numbered image.

    LLM-assisted: Codex generated the structure of this test.
    """
    image = np.arange(784).reshape(28, 28)
    for width in layouts.WIDTHS:
        orders = set()
        for seed in layouts.LAYOUT_SEEDS:
            indices = layouts.patch_order(width, seed)
            assert np.array_equal(np.sort(indices), np.arange(784))
            orders.add(tuple(indices))
            shuffled = indices.reshape(28, 28)
            for i in range(0, 28, width):
                for j in range(0, 28, width):
                    y, x = divmod(shuffled[i, j], 28)
                    assert x % width == y % width == 0
                    assert np.array_equal(shuffled[i:i+width, j:j+width], image[y:y+width, x:x+width])
        assert len(orders) == (1 if width == 28 else 3)
    assert np.array_equal(layouts.patch_order(28, None), image.ravel())
    with pytest.raises(ValueError):
        layouts.patch_order(3, 2026)


def test_same_mapping_for_both_splits_and_unchanged_labels():
    """The first pixel layout must match the original control.

    LLM-assisted: Codex generated the structure of this test.
    """
    X = np.arange(5 * 784).reshape(5, 784)
    y = np.arange(5)
    fit, val, labels, truth = layouts.arrange((X[:3], X[3:], y[:3], y[3:]), 1, 2026, "cpu")
    combined = torch.cat([fit, val]).numpy().reshape(5, 784)
    assert np.array_equal(combined, data.shuffle_pixels(X))
    assert np.array_equal(labels.numpy(), y[:3]) and np.array_equal(truth, y[3:])


def test_dense_starts_with_the_project_two_probabilities():
    """Check weight orientation, scaling, biases and activations.

    LLM-assisted: Codex generated the structure of this test.
    """
    X = np.random.default_rng(7).random((20, 784))
    net = NeuralNetwork([784, 256, 128, 10], ["relu", "relu", "softmax"],
                        cost="cross_entropy", seed=2027)
    model = layouts.dense(2027)
    with torch.no_grad():
        output = model(torch.as_tensor(X, dtype=torch.float32)).softmax(dim=1)
    assert np.allclose(output.numpy(), net.predict(X), atol=1e-6)


def test_small_layout_fit_repeats():
    """Check seed pairing and the confusion counts on the CPU.

    LLM-assisted: Codex generated the structure of this test.
    """
    X = np.random.default_rng(20).random((80, 784))
    y = np.arange(80) % 10
    split = layouts.arrange((X[:50], X[50:], y[:50], y[50:]), 4, 2026, "cpu")
    first = layouts.run(split, "cnn", 2026, 0.001, 0.5, 2)
    second = layouts.run(split, "cnn", 2026, 0.001, 0.5, 2)
    assert np.array_equal(first["confusion"], second["confusion"])
    assert first["confusion"].trace() == round(first["validation"] * 30)
    assert np.all(first["confusion"].sum(axis=1) == 3)



def test_dense_relabelling_undoes_a_permutation():
    """Relabel only the input rows of the NumPy weight matrix.

    LLM-assisted: Codex generated the structure of this test.
    """
    X = np.random.default_rng(8).random((32, 784))
    order = layouts.patch_order(1, 2026)
    net = NeuralNetwork([784, 256, 128, 10], ["relu", "relu", "softmax"],
                        cost="cross_entropy", seed=2026)
    before = net.predict(X)
    weights, _ = net.layers(net.theta)[0]
    norm = np.linalg.norm(weights)
    weights[:] = weights[order]
    assert np.allclose(before, net.predict(X[:, order]), atol=1e-12, rtol=0)
    assert np.linalg.norm(weights) == pytest.approx(norm)


def test_neighbour_count_has_the_expected_bounds():
    """Test both directions and the within-tile lower bound.

    LLM-assisted: Codex generated the structure of this test.
    """
    assert layouts.preserved_pairs(np.arange(784)) == 1.0
    assert layouts.preserved_pairs(np.arange(784)[::-1]) == 0.0
    for width in layouts.WIDTHS:
        minimum = (28 - 28 // width) / 27
        for seed in layouts.LAYOUT_SEEDS:
            order = layouts.patch_order(width, seed)
            assert minimum <= layouts.preserved_pairs(order) <= 1.0
