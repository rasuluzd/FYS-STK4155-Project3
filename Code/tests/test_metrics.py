"""Tests of metrics.py on examples small enough to check by hand.

LLM-assisted
------------
Tool: Claude Code (October-December 2026)
Code level: 2 (snippet)
Role: Suggested hand-checkable examples for the measures in metrics.py.
Modifications: I wrote the test functions and ran them against metrics.py.
"""

import numpy as np
import pytest

import metrics


def test_accuracy_and_binomial_standard_error():
    """LLM-assisted: Tool: Claude Code. Role: suggested this hand-checkable accuracy example.
    Modifications: I wrote and ran the test.
    """
    correct = np.array([True] * 80 + [False] * 20)
    p, se = metrics.accuracy_se(correct)
    assert p == pytest.approx(0.8)
    assert se == pytest.approx(np.sqrt(0.8 * 0.2 / 100))


def test_paired_difference_of_identical_models_is_exactly_zero():
    """LLM-assisted: Tool: Claude Code. Role: suggested this identical-model example.
    Modifications: I wrote and ran the test.
    """
    correct = np.array([True, False, True, True])
    assert metrics.paired_difference(correct, correct) == (0.0, 0.0)


def test_paired_difference_by_hand():
    """LLM-assisted: Tool: Claude Code. Role: suggested this by-hand paired example.
    Modifications: I wrote and ran the test.
    """
    a = np.array([1, 1, 1, 0], dtype=bool)
    b = np.array([1, 0, 0, 0], dtype=bool)
    difference, se = metrics.paired_difference(a, b)  # d = (0, 1, 1, 0)
    assert difference == pytest.approx(0.5)
    assert se == pytest.approx(np.std([0, 1, 1, 0], ddof=1) / 2)


def test_paired_error_is_smaller_than_the_unpaired_one_when_models_agree():
    """LLM-assisted: Tool: Claude Code. Role: suggested this paired-versus-unpaired comparison.
    Modifications: I wrote and ran the test.
    """
    rng = np.random.default_rng(0)
    a = rng.random(5000) < 0.9
    b = a.copy()
    b[:100] = ~b[:100]  # the second model differs on 2 % of the images only
    _, paired = metrics.paired_difference(a, b)
    unpaired = np.hypot(metrics.accuracy_se(a)[1], metrics.accuracy_se(b)[1])
    assert paired < unpaired


def test_class_report_by_hand():
    """LLM-assisted: Tool: Claude Code. Role: suggested this by-hand class-report example.
    Modifications: I wrote and ran the test.
    """
    labels = np.array([0, 0, 0, 1, 1, 2])
    predictions = np.array([0, 0, 1, 1, 1, 0])
    report = metrics.class_report(labels, predictions, n_classes=3)
    assert np.array_equal(report["confusion"], [[2, 1, 0], [0, 2, 0], [1, 0, 0]])
    assert report["recall"] == pytest.approx([2 / 3, 1.0, 0.0])
    assert report["precision"] == pytest.approx([2 / 3, 2 / 3, 0.0])
    assert report["f1"][1] == pytest.approx(0.8)


def test_roc_of_perfect_and_of_useless_scores():
    """LLM-assisted: Tool: Claude Code. Role: suggested this perfect-and-useless ROC example.
    Modifications: I wrote and ran the test.
    """
    labels = np.array([0, 0, 1, 1])
    perfect = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.1, 0.9]])
    assert metrics.roc_one_vs_rest(labels, perfect)["auc"] == [1.0, 1.0]
    constant = np.full((4, 2), 0.5)
    assert metrics.roc_one_vs_rest(labels, constant)["auc"] == [0.5, 0.5]


def test_times_wrong_counts_models_per_image():
    """LLM-assisted: Tool: Claude Code. Role: suggested this per-image count example.
    Modifications: I wrote and ran the test.
    """
    correct = np.array([[True, False, False], [True, True, False]])
    assert np.array_equal(metrics.times_wrong(correct), [0, 1, 2])


def test_share_of_errors_inside_a_block():
    """LLM-assisted: Tool: Claude Code. Role: suggested this block-share example.
    Modifications: I wrote and ran the test.
    """
    confusion = np.array([[5, 2, 0], [1, 5, 0], [0, 1, 5]])  # 4 errors, 3 of them between classes 0 and 1
    assert metrics.share_inside(confusion, [0, 1]) == pytest.approx(0.75)
