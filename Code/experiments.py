"""
The four stages of the study. Each stage stores what it finds in results/.

    python experiments.py search   [models]   5-fold cross-validation over each model's grid
    python experiments.py history  [models]   validation accuracy per epoch, picks the epochs
    python experiments.py curves   [models]   learning curves and the pixel-shuffle experiment
    python experiments.py final    [models]   fit on all 60 000 images, test set once

Without model names a stage runs for all five models. The stages must run in this order,
because each one uses earlier choices. Only the final stage scores models on the
test images. It refuses to run twice for the same model.

LLM-assisted
------------
Code level 4. Claude Code wrote this module and Codex revised it.
Tested in tests/test_experiments.py.
"""

import sys
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV, StratifiedKFold

import data
from models import MODELS, SEED, inner_workings, make, n_parameters
from plot_style import RESULTS_DIR, load_results, save_results

SIZES = [500, 1000, 2000, 5000, 10_000, 20_000, 50_000]
N_REPEATS = 3
N_FOLDS = 5


def accuracy(model, X, y):
    """LLM-assisted: Claude Code wrote this function."""
    return float(np.mean(model.predict(X) == y))


# ----------------------------------------------------------------------------------------------
# Stage 1: hyperparameters by cross-validation
# ----------------------------------------------------------------------------------------------
def search(name, X=None, y=None, grid=None, output=None):
    """Mean and standard error of the 5-fold accuracy for every cell of the model's grid.

    LLM-assisted: Claude Code wrote this function and Codex revised it.
    """
    if X is None:
        X, y = data.tuning_subset()
    grid = grid or MODELS[name]["grid"]
    folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    cv = GridSearchCV(make(name), grid, cv=folds, scoring="accuracy", refit=False,
                      return_train_score=True, n_jobs=MODELS[name]["jobs"])
    try:
        cv.fit(X, y)
    except ValueError as error:
        save_results(f"failed_{name}", {"axes": grid, "error": str(error)})
        raise

    first, second = grid  # the two hyperparameter names: rows and columns of the tables
    shape = (len(grid[first]), len(grid[second]))
    tables = {key: np.zeros(shape) for key in ("validation", "se", "training", "fit_seconds")}
    fold_scores = np.array([cv.cv_results_[f"split{k}_test_score"] for k in range(N_FOLDS)])
    invalid = ~np.isfinite(fold_scores).all(axis=0) | ~np.isfinite(cv.cv_results_["mean_train_score"])
    if invalid.any():
        failed = [cv.cv_results_["params"][i] for i in np.flatnonzero(invalid)]
        save_results(f"failed_{name}", {"cells": failed})
        raise FloatingPointError(f"Invalid scores for {name} at {failed}")
    tables["fold_scores"] = np.zeros((*shape, N_FOLDS))
    for cell, params in enumerate(cv.cv_results_["params"]):
        i, j = grid[first].index(params[first]), grid[second].index(params[second])
        tables["fold_scores"][i, j] = fold_scores[:, cell]
        tables["validation"][i, j] = fold_scores[:, cell].mean()
        tables["se"][i, j] = fold_scores[:, cell].std(ddof=1) / np.sqrt(N_FOLDS)
        tables["training"][i, j] = cv.cv_results_["mean_train_score"][cell]
        tables["fit_seconds"][i, j] = cv.cv_results_["mean_fit_time"][cell]

    i, j = np.unravel_index(np.argmax(tables["validation"]), shape)
    chosen = {first: grid[first][i], second: grid[second][j]}
    print(f"{name}: chose {chosen}, accuracy {tables['validation'][i, j]:.4f} +- {tables['se'][i, j]:.4f}")
    return save_results(output or f"search_{name}", {"axes": grid, "chosen": chosen, **tables})


def chosen(name):
    """The hyperparameters picked by the search, and the number of epochs picked by history.

    LLM-assisted: Claude Code wrote this function.
    """
    params = dict(load_results(f"search_{name}")["chosen"])
    if "max_epochs" in MODELS[name]:
        params["epochs"] = load_results(f"history_{name}")["epochs"]
    return params


# ----------------------------------------------------------------------------------------------
# Stage 2: how long to train
# ----------------------------------------------------------------------------------------------
def history(name):
    """Validation accuracy after every epoch; the epoch with the highest value is kept.

    The forest has no training length. The boosting model stops by itself on a tenth of its
    training data, so the loss histories and number of iterations are stored.

    LLM-assisted: Claude Code wrote this function.
    """
    if name == "forest":
        return None
    X_fit, X_val, y_fit, y_val = data.fit_validation()
    params = dict(load_results(f"search_{name}")["chosen"])
    if name == "boosting":
        model = make(name, **params).fit(X_fit, y_fit)
        return save_results("history_boosting", {
            "iterations": model.n_iter_, "validation_loss": -model.validation_score_,
            "training_loss": -model.train_score_})

    model = make(name, epochs=MODELS[name]["max_epochs"], **params)
    sample = slice(0, 10_000)  # training accuracy is followed on the first 10 000 fit images
    validation, training = [], []

    def after_epoch(*theta):  # the own network passes its parameters, the CNN passes nothing
        """LLM-assisted: Claude Code wrote this function."""
        validation.append(float(np.mean(model.predict(X_val, *theta) == y_val)))
        training.append(float(np.mean(model.predict(X_fit[sample], *theta) == y_fit[sample])))

    model.fit(X_fit, y_fit, on_epoch=after_epoch)
    epochs = int(np.argmax(validation)) + 1
    print(f"{name}: best validation accuracy {max(validation):.4f} after {epochs} epochs")
    return save_results(f"history_{name}", {"epochs": epochs, "validation": validation, "training": training})


# ----------------------------------------------------------------------------------------------
# Stage 3: learning curves and the pixel shuffle
# ----------------------------------------------------------------------------------------------
def one_fit(name, params, X_fit, y_fit, X_val, y_val, n, repeat, shuffled):
    """Fit on n random fit images and score on the validation images.

    LLM-assisted: Claude Code wrote this function.
    """
    if shuffled:
        X_fit, X_val = data.shuffle_pixels(X_fit), data.shuffle_pixels(X_val)
    rows = np.random.default_rng([SEED, repeat]).permutation(len(X_fit))[:n]
    model = make(name, seed=SEED + repeat, **params)
    if "epochs" in params:  # approximately equal image presentations across sizes
        model.set_params(epochs=round(params["epochs"] * len(X_fit) / n))
    start = time.perf_counter()
    model.fit(X_fit[rows], y_fit[rows])
    seconds = time.perf_counter() - start
    return {"n": n, "repeat": repeat, "shuffled": shuffled, "seconds": seconds,
            "validation": accuracy(model, X_val, y_val),
            "training": accuracy(model, X_fit[rows[:10_000]], y_fit[rows[:10_000]])}


def curves(name, sizes=SIZES, repeats=N_REPEATS):
    """Validation accuracy against the number of training images, and with shuffled pixels.

    Every size is repeated with different random subsets and seeds. At the largest size the
    subset is all the fit images, so the repeats there differ in the seed only.

    LLM-assisted: Claude Code wrote this function.
    """
    split = data.fit_validation()
    X_fit, X_val, y_fit, y_val = split
    tasks = [(n, r, False) for n in sizes for r in range(repeats)]
    tasks += [(max(sizes), r, True) for r in range(repeats)]
    runs = Parallel(n_jobs=MODELS[name]["jobs"], verbose=5)(
        delayed(one_fit)(name, chosen(name), X_fit, y_fit, X_val, y_val, *task) for task in tasks)
    return save_results(f"curves_{name}", {"runs": runs})


# ----------------------------------------------------------------------------------------------
# Stage 4: final models and the test set
# ----------------------------------------------------------------------------------------------
def final(name):
    """Fit on all 60 000 training images and store the predictions for the 10 000 test images.

    LLM-assisted: Claude Code wrote this function.
    """
    path = RESULTS_DIR / f"final_{name}.npz"
    if path.exists():
        raise SystemExit(f"{path.name} exists: the test set has already been used for {name}. "
                         "Use a separate clean copy for an independent reproduction.")
    X, y = data.load_train()
    model = make(name, **chosen(name))
    start = time.perf_counter()
    model.fit(X, y)
    seconds = time.perf_counter() - start

    X_test, y_test = data.load_test()
    probabilities = model.predict_proba(X_test)
    np.savez_compressed(path, probabilities=probabilities, labels=y_test, **inner_workings(model, X[:10]))
    test_accuracy = float(np.mean(np.argmax(probabilities, axis=1) == y_test))
    print(f"{name}: test accuracy {test_accuracy:.4f}, fitted in {seconds:.0f} s")
    return save_results(f"final_{name}", {
        "hyperparameters": chosen(name), "seed": SEED, "fit_seconds": seconds,
        "parameters": n_parameters(model), "training_accuracy": accuracy(model, X, y),
        "test_accuracy": test_accuracy})


STAGES = {"search": search, "history": history, "curves": curves, "final": final}

if __name__ == "__main__":
    # LLM-assisted: Codex wrote the argument checks.
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
        raise SystemExit("Usage: python experiments.py {search,history,curves,final} [model ...]")
    stage, *names = sys.argv[1:]
    unknown = sorted(set(names) - set(MODELS))
    if unknown:
        raise SystemExit(f"Unknown models: {', '.join(unknown)}. Choose from {', '.join(MODELS)}.")
    for name in names or MODELS:
        STAGES[stage](name)
