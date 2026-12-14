"""
The five classifiers of the study, in one table.

    logistic  softmax regression: the project-2 network with no hidden layer (own code)
    ffnn      feed-forward network 784-256-128-10 with ReLU (own code from project 2)
    forest    random forest of 300 trees (scikit-learn)
    boosting  histogram gradient boosting with early stopping (scikit-learn)
    cnn       small convolutional network (PyTorch, see convnet.py)

Each entry holds the model with its fixed settings, the two hyperparameters that are searched
with cross-validation, and how many fits may run at the same time on this machine.

LLM-assisted
------------
Code level 4. Claude Code wrote this module and proposed the hyperparameter grids.
Tested in tests/test_models.py.
"""

from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from convnet import ConvNetClassifier
from estimators import NeuralNetClassifier

SEED = 2026

MODELS = {
    "logistic": {
        "label": "Logistic regression",
        "estimator": NeuralNetClassifier(hidden=(), penalty="l2", epochs=20),
        "grid": {"gamma": [3e-4, 1e-3, 3e-3, 1e-2, 3e-2], "lam": [0.0, 1e-5, 1e-4, 1e-3, 1e-2]},
        "names": {"gamma": r"learning rate $\eta$", "lam": r"$L_2$ penalty $\lambda$"},
        "max_epochs": 40,
        "jobs": 10,
    },
    "ffnn": {
        "label": "Feed-forward network",
        "estimator": NeuralNetClassifier(hidden=(256, 128), activation="relu", penalty="l2", epochs=15),
        "grid": {"gamma": [1e-4, 3e-4, 1e-3, 3e-3], "lam": [0.0, 1e-5, 1e-4, 1e-3, 1e-2]},
        "names": {"gamma": r"learning rate $\eta$", "lam": r"$L_2$ penalty $\lambda$"},
        "max_epochs": 30,
        "jobs": 5,  # ten of these fits at once need more than 10 GB of memory
    },
    "forest": {
        "label": "Random forest",
        "estimator": RandomForestClassifier(n_estimators=300, n_jobs=-1),
        "grid": {"max_features": [14, 28, 56, 112], "min_samples_leaf": [1, 2, 5, 10]},
        "names": {"max_features": "features per split $m$", "min_samples_leaf": "images per leaf $s$"},
        "jobs": 1,  # the forest already uses every core
    },
    "boosting": {
        "label": "Gradient boosting",
        "estimator": HistGradientBoostingClassifier(max_iter=500, max_leaf_nodes=None, early_stopping=True),
        "grid": {"learning_rate": [0.05, 0.1, 0.2], "max_depth": [2, 4, 6, 8]},
        "names": {"learning_rate": r"learning rate $\nu$", "max_depth": "tree depth $d$"},
        "jobs": 5,
    },
    "cnn": {
        "label": "Convolutional network",
        # 30 epochs in the search: with 10 the largest learning rate that did not diverge won (README)
        "estimator": ConvNetClassifier(epochs=30),
        "grid": {"dropout": [0.0, 0.25, 0.5], "lr": [3e-4, 1e-3, 3e-3, 1e-2]},
        "names": {"dropout": "dropout rate $q$", "lr": r"learning rate $\eta$"},
        "max_epochs": 20,
        "jobs": 5,
    },
}


def make(name, seed=SEED, **hyperparameters):
    """A fresh, unfitted model with the given hyperparameters and seed.

    LLM-assisted: Claude Code wrote this function.
    """
    model = clone(MODELS[name]["estimator"]).set_params(**hyperparameters)
    seed_name = "random_state" if "random_state" in model.get_params() else "seed"
    return model.set_params(**{seed_name: seed})


def n_parameters(model):
    """Size proxy: count weights and biases for networks, nodes for tree ensembles.

    LLM-assisted: Claude Code wrote this function.
    """
    if isinstance(model, NeuralNetClassifier):
        return model.net_.theta.size
    if isinstance(model, ConvNetClassifier):
        return sum(p.numel() for p in model.net_.parameters())
    if isinstance(model, RandomForestClassifier):
        return sum(tree.tree_.node_count for tree in model.estimators_)
    # shortcut: _predictors is a private attribute of scikit-learn 1.9, check it when upgrading
    return sum(len(tree.nodes) for iteration in model._predictors for tree in iteration)


def inner_workings(model, images):
    """What a fitted model has learned, as arrays that can be drawn as 28 x 28 pictures.

    LLM-assisted: Claude Code wrote this function.
    """
    if isinstance(model, NeuralNetClassifier) and not model.hidden:
        weights, _ = model.net_.layers(model.net_.theta)[0]
        return {"weights": weights.T}  # one row of 784 weights per class
    if isinstance(model, RandomForestClassifier):
        return {"importances": model.feature_importances_}
    if isinstance(model, ConvNetClassifier):
        filters, feature_maps = model.first_layer(images)
        return {"filters": filters, "feature_maps": feature_maps}
    return {}
