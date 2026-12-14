"""Tests of the experiment stages. They write to a temporary folder, never to results/.

LLM-assisted
------------
Code level 3. Claude Code and Codex generated the structure of these training checks.
"""

import numpy as np
import pytest

import data
import experiments
import plot_style


@pytest.fixture
def results_folder(tmp_path, monkeypatch):
    """LLM-assisted: Claude Code generated the structure of this fixture."""
    monkeypatch.setattr(plot_style, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(experiments, "RESULTS_DIR", tmp_path)
    return tmp_path


def test_search_fills_the_grid_and_picks_its_best_cell(results_folder):
    """LLM-assisted: Claude Code generated the structure of this test."""
    X, y = data.tuning_subset()
    grid = {"max_features": [5, 28], "min_samples_leaf": [1, 20]}
    experiments.search("forest", X[:400], y[:400], grid)
    result = plot_style.load_results("search_forest")
    validation = np.array(result["validation"])
    scores = np.array(result["fold_scores"])
    assert scores.shape == (2, 2, 5)
    assert np.allclose(validation, scores.mean(axis=2))
    assert validation.shape == (2, 2) and np.all((validation > 0.1) & (validation <= 1.0))
    assert np.all(np.array(result["training"]) >= validation)
    i, j = np.unravel_index(np.argmax(validation), (2, 2))
    assert result["chosen"] == {"max_features": grid["max_features"][i],
                                "min_samples_leaf": grid["min_samples_leaf"][j]}


def test_one_fit_trains_longer_on_fewer_images(monkeypatch):
    """LLM-assisted: Claude Code generated the structure of this test and Codex revised it."""
    model = experiments.make("logistic")
    monkeypatch.setattr(experiments, "make", lambda *args, **kwargs: model)
    X_fit, X_val, y_fit, y_val = [part[:600] for part in data.fit_validation()]
    run = experiments.one_fit("logistic", {"epochs": 2}, X_fit, y_fit, X_val, y_val, n=300, repeat=0, shuffled=True)
    assert model.epochs == 4
    assert run["n"] == 300 and run["shuffled"] and 0.1 < run["validation"] <= 1.0


def test_final_refuses_to_read_the_test_set_twice(results_folder):
    """LLM-assisted: Claude Code generated the structure of this test."""
    (results_folder / "final_forest.npz").write_bytes(b"")
    with pytest.raises(SystemExit, match="already been used"):
        experiments.final("forest")


def test_invalid_grid_cell_is_logged_before_selection(results_folder, monkeypatch):
    """One of two rates diverges in every fold.

    LLM-assisted: Codex generated the structure of this test.
    """
    monkeypatch.setitem(experiments.MODELS["logistic"], "jobs", 1)
    grid = {"gamma": [0.001, 1e14], "lam": [0.0]}
    X = np.tile(np.eye(10), (8, 1))
    y = np.arange(len(X)) % 10
    with pytest.warns(), pytest.raises(FloatingPointError, match="Invalid scores"):
        experiments.search("logistic", X, y, grid)
    assert plot_style.load_results("failed_logistic")["cells"] == [{"gamma": 1e14, "lam": 0.0}]
    assert not (results_folder / "search_logistic.json").exists()
