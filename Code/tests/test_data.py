"""Tests of data.py.

LLM-assisted
------------
Tool: Claude Code and Codex (October-December 2026)
Code level: 2 (snippet)
Role: Suggested simple checks of the data format and the train/validation split.
Modifications: I wrote the test functions and ran them against data.py.
"""

import numpy as np

import data


def test_training_images_have_the_documented_format():
    """LLM-assisted: Tool: Claude Code. Role: suggested this format and class-balance check.
    Modifications: I wrote and ran the test.
    """
    X, y = data.load_train()
    assert X.shape == (60_000, 784) and y.shape == (60_000,)
    assert X.min() == 0.0 and X.max() == 1.0
    assert np.array_equal(np.bincount(y), np.full(10, 6000))  # ten balanced classes


def test_all_split_indices_are_disjoint_and_tuning_is_nested(monkeypatch):
    """LLM-assisted: Tool: Codex. Role: suggested this split and nesting check.
    Modifications: I wrote and ran the test.
    """
    labels = np.repeat(np.arange(10), 6000)
    rows = np.arange(len(labels))
    monkeypatch.setattr(data, "load_train", lambda: (rows, labels))
    fit, val, y_fit, y_val = data.fit_validation()
    tuning, y_tuning = data.tuning_subset()
    assert np.array_equal(np.sort(np.concatenate([fit, val])), rows)
    assert np.array_equal(np.bincount(y_fit), np.full(10, 5000))
    assert np.array_equal(np.bincount(y_val), np.full(10, 1000))
    assert np.array_equal(np.bincount(y_tuning), np.full(10, 1000))
    assert np.all(np.isin(tuning, fit))
    assert np.array_equal(labels[tuning], y_tuning)


def test_pixel_shuffle_is_one_fixed_permutation():
    """LLM-assisted: Tool: Claude Code. Role: suggested this fixed-permutation check.
    Modifications: I wrote and ran the test.
    """
    X = np.arange(3 * 784, dtype=float).reshape(3, 784)
    shuffled = data.shuffle_pixels(X)
    assert not np.array_equal(shuffled, X)
    assert np.array_equal(np.sort(shuffled, axis=1), X)  # every image keeps its pixel values
    assert np.array_equal(shuffled[1] - shuffled[0], np.full(784, 784.0))  # same order in every image
    assert np.array_equal(shuffled, data.shuffle_pixels(X))  # and the same order in every call
