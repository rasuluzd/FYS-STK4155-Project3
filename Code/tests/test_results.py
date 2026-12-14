"""Checks on the archived runs.

LLM-assisted
------------
Code level 3. Codex generated the structure of these archive checks.
"""

import numpy as np
import pytest

import data
import evaluation
import experiments
import metrics
from models import make
from plot_style import load_results
from tree_checks import prefix_scores, split_importance


def test_archive_matches_official_labels_and_model_selection():
    """LLM-assisted: Codex generated the structure of this test."""
    official = data._read("t10k-labels-idx1-ubyte.gz", 8)
    assert np.array_equal(np.bincount(official), np.full(10, 1000))
    for name, run in evaluation.paired_runs().items():
        assert np.array_equal(run["labels"], official)
        assert run["hyperparameters"] == experiments.chosen(name)
        grid = load_results(f"search_{name}")
        best = np.unravel_index(np.argmax(grid["validation"]), np.shape(grid["validation"]))
        for (key, values), i in zip(grid["axes"].items(), best):
            assert values[i] == grid["chosen"][key]
        if "epochs" in run["hyperparameters"]:
            scores = load_results(f"history_{name}")["validation"]
            assert np.argmax(scores) + 1 == run["hyperparameters"]["epochs"]


def test_shirt_auc_splits_the_negative_population():
    """LLM-assisted: Codex generated the structure of this test."""
    for run in evaluation.paired_runs().values():
        y, probabilities = run["labels"], run["probabilities"]
        all_classes, similar, other = metrics.shirt_aucs(y, probabilities, data.UPPER_BODY)
        assert all_classes == pytest.approx((similar + 2 * other) / 3)
        assert all_classes == pytest.approx(metrics.roc_one_vs_rest(y, probabilities)["auc"][6])


def test_paired_counts_recover_the_difference():
    """LLM-assisted: Codex generated the structure of this test."""
    correct, _ = evaluation.correct_matrix()
    for a, b in zip(correct, correct[1:]):
        delta, error = metrics.paired_difference(a, b)
        wins, losses = np.sum(a & ~b), np.sum(b & ~a)
        assert delta == pytest.approx((wins - losses) / len(a))
        assert error ** 2 == pytest.approx(((wins + losses) / len(a) - delta ** 2) / (len(a) - 1))


def test_prefix_matches_the_whole_forest():
    """LLM-assisted: Codex generated the structure of this test."""
    X = np.random.default_rng(7).normal(size=(160, 5))
    y = np.where(X[:, 3] > 0, 3, 7)
    model = make("forest", n_estimators=5).fit(X, y)
    scores = prefix_scores(model, X, y, [1, 5])
    assert scores[-1]["accuracy"] == model.score(X, y)
    with pytest.raises(ValueError):
        prefix_scores(model, X, y, [6])


def test_boosting_gain_uses_the_split_feature():
    """LLM-assisted: Codex generated the structure of this test."""
    X = np.zeros((120, 5))
    X[:60, 3] = 1
    model = make("boosting", max_iter=3, early_stopping=False).fit(X, X[:, 3])
    assert np.allclose(split_importance(model), [0, 0, 0, 1, 0])
    check = load_results("boosting_check")
    assert check["nodes"] == load_results("final_boosting")["parameters"]
    assert len(check["gain"]) == 784
    assert sum(check["gain"]) == pytest.approx(1.0)


def test_all_curve_points_use_the_same_repeat_ids():
    """LLM-assisted: Codex generated the structure of this test."""
    for name in evaluation.ORDER:
        runs = load_results(f"curves_{name}")["runs"]
        expected = {(n, r, False) for n in experiments.SIZES for r in range(experiments.N_REPEATS)}
        expected.update((50_000, r, True) for r in range(experiments.N_REPEATS))
        assert {(r["n"], r["repeat"], r["shuffled"]) for r in runs} == expected
        assert len(runs) == len(expected)


def test_paired_rate_rerun_matches_the_archived_means():
    """Recover the original cell means from the repeated folds.

    LLM-assisted: Codex generated the structure of this test.
    """
    study = load_results("boosting_rates")
    grid = load_results("search_boosting")
    depth = grid["axes"]["max_depth"].index(6)
    for rate, folds in zip(study["axes"]["learning_rate"], study["fold_scores"]):
        i = grid["axes"]["learning_rate"].index(rate)
        assert len(folds[0]) == experiments.N_FOLDS
        assert np.mean(folds[0]) == pytest.approx(grid["validation"][i][depth])
        assert np.std(folds[0], ddof=1) / np.sqrt(5) == pytest.approx(grid["se"][i][depth])


def test_layout_archive_covers_the_design():
    """Count each seed once and check every validation matrix.

    LLM-assisted: Codex generated the structure of this test.
    """
    import layouts

    saved = load_results("layouts")
    runs = saved["runs"]
    assert saved["fit"] == 50_000 and saved["validation"] == 10_000
    assert {(s["width"], s["layout"]) for s in saved["search"]} == {(28, None), (1, 2026)}
    expected = 0
    for width in layouts.WIDTHS:
        for layout in ((None,) if width == 28 else layouts.LAYOUT_SEEDS):
            models = ("cnn", "dense") if width in (1, 28) else ("cnn",)
            for name in models:
                scores = evaluation.layout_scores(runs, width, layout, name)
                assert np.all((scores >= 0) & (scores <= 100))
                expected += len(scores)
    trials = {(lr, q, epoch) for lr in (0.001, 0.003) for q in (0, 0.5) for epoch in (10, 19, 30)}
    for search in saved["search"]:
        assert len(search["trials"]) == 12
        assert {(t["lr"], t["dropout"], t["epochs"]) for t in search["trials"]} == trials
        best = max(search["trials"], key=lambda t: (t["accuracy"], -t["epochs"]))
        assert all(best[k] == v for k, v in search["chosen"].items())
        if search["chosen"] != layouts.CNN:
            expected += len(evaluation.layout_scores(runs, search["width"], search["layout"],
                                                     schedule="tuned"))
    assert len(runs) == expected
    for run in runs:
        if run["schedule"] == "tuned":
            settings = next(s["chosen"] for s in saved["search"] if s["width"] == run["width"])
        else:
            settings = layouts.CNN if run["model"] == "cnn" else layouts.DENSE
        assert all(run[k] == v for k, v in settings.items())
