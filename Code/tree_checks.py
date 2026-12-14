"""Additional checks using training data only. No fitted model is selected here.

LLM-assisted
------------
Code level 4. Codex wrote this module. Tested in tests/test_results.py.
"""

import numpy as np

import data
from experiments import search
from models import SEED, make, n_parameters
from plot_style import load_results, save_results


def compare_rates():
    """Recover the paired scores for the close depth-six cells.

    LLM-assisted: Codex wrote this function.
    """
    grid = {"learning_rate": [0.05, 0.1], "max_depth": [6]}
    search("boosting", grid=grid, output="boosting_rates")
    scores = np.array(load_results("boosting_rates")["fold_scores"])
    differences = scores[1, 0] - scores[0, 0]
    print("Depth six, 0.10 minus 0.05 by fold (points)", np.round(100 * differences, 2))


def split_importance(model):
    """Fraction of total split gain assigned to each pixel.

    LLM-assisted: Codex wrote this function.
    """
    # scikit-learn 1.9.0 stores one tree per class and round in this private attribute.
    gains = np.zeros(model.n_features_in_)
    for trees in model._predictors:
        for tree in trees:
            nodes = tree.nodes
            splits = nodes[nodes["is_leaf"] == 0]
            np.add.at(gains, splits["feature_idx"], splits["gain"])
    if gains.sum() <= 0:
        raise ValueError("No positive split gain in this ensemble")
    return gains / gains.sum()


def boosting_check():
    """Recover the final number of rounds and gains without accessing any test labels.

    LLM-assisted: Codex wrote this function.
    """
    saved = load_results("final_boosting")
    X, y = data.load_train()
    model = make("boosting", seed=saved["seed"], **saved["hyperparameters"]).fit(X, y)
    nodes = n_parameters(model)
    accuracy = float(np.mean(model.predict(X) == y))
    if nodes != saved["parameters"] or accuracy != saved["training_accuracy"]:
        raise ValueError("The refit differs from the archived training summary")
    print(f"Boosting: {model.n_iter_} rounds, {nodes} nodes, training accuracy {accuracy:.6f}")
    return save_results("boosting_check", {
        "rounds": model.n_iter_, "trees_per_round": model.n_trees_per_iteration_,
        "nodes": nodes, "training_accuracy": accuracy, "gain": split_importance(model),
    })


def prefix_scores(forest, X, y, sizes):
    """Score successive groups of trees from one forest on the same observations.

    LLM-assisted: Codex wrote this function.
    """
    if not sizes or max(sizes) > len(forest.estimators_) or min(sizes) < 1:
        raise ValueError("Each prefix must contain between one and all fitted trees")
    total = np.zeros((len(y), len(forest.classes_)))
    scores = []
    for count, tree in enumerate(forest.estimators_, start=1):
        total += tree.predict_proba(X)
        if count in sizes:
            prediction = forest.classes_[total.argmax(axis=1)]
            scores.append({"trees": count, "accuracy": float(np.mean(prediction == y))})
    return scores


def forest_check():
    """Measure the effect of averaging at the already fixed forest settings.

    LLM-assisted: Codex wrote this function.
    """
    X, X_val, y, y_val = data.fit_validation()
    params = load_results("search_forest")["chosen"]
    sizes = [1, 5, 10, 25, 50, 100, 150, 200, 300]
    runs = []
    for seed in range(SEED, SEED + 3):
        forest = make("forest", seed=seed, **params).fit(X, y)
        scores = prefix_scores(forest, X_val, y_val, sizes)
        runs.append({"seed": seed, "scores": scores})
        print(f"Forest seed {seed}: {scores[0]['accuracy']:.4f} to {scores[-1]['accuracy']:.4f}")
    return save_results("forest_check", {"runs": runs})


if __name__ == "__main__":
    compare_rates()
    boosting_check()
    forest_check()
