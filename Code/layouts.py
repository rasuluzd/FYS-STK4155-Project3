"""Development experiments on the arrangement of the 784 input pixels.

LLM-assisted
------------
Code level 4. Codex wrote this module. Tested in tests/test_layouts.py.
"""

import time

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn

import data
from convnet import cnn, fit_batches
from network import NeuralNetwork
from plot_style import save_results

WIDTHS = (28, 1, 2, 4, 7, 14)
LAYOUT_SEEDS = (2026, 2027, 2028)
MODEL_SEEDS = (2026, 2027, 2028)
CNN = dict(lr=0.003, dropout=0.5, epochs=19)
DENSE = dict(lr=0.001, dropout=0.0, epochs=27)


def patch_order(width, seed):
    """Return the original pixel index at each new position.

    LLM-assisted: Codex wrote this function.
    """
    if width <= 0 or 28 % width:
        raise ValueError("Patch width must divide 28")
    if width == 28:
        return np.arange(784)
    n = 28 // width
    grid = np.arange(784).reshape(n, width, n, width)
    tiles = grid.transpose(0, 2, 1, 3).reshape(n * n, width, width)
    order = np.random.default_rng(seed).permutation(n * n)
    shuffled = tiles[order].reshape(n, n, width, width)
    return shuffled.transpose(0, 2, 1, 3).reshape(-1)


def preserved_pairs(order):
    """Count right and down neighbours kept in the same direction.

    LLM-assisted: Codex wrote this function.
    """
    source = order.reshape(28, 28)
    left, right = source[:, :-1], source[:, 1:]
    horizontal = (right == left + 1) & (right % 28 != 0)
    vertical = source[1:] == source[:-1] + 28
    return (horizontal.sum() + vertical.sum()) / (2 * 28 * 27)


def dense(seed):
    """Copy the Project 2 network's starting weights into PyTorch.

    LLM-assisted: Codex wrote this function.
    """
    net = NeuralNetwork([784, 256, 128, 10], ["relu", "relu", "softmax"],
                        cost="cross_entropy", seed=seed)
    layers = [nn.Linear(784, 256), nn.Linear(256, 128), nn.Linear(128, 10)]
    with torch.no_grad():
        for layer, (weights, bias) in zip(layers, net.layers(net.theta)):
            layer.weight.copy_(torch.as_tensor(weights.T))
            layer.bias.copy_(torch.as_tensor(bias))
    return nn.Sequential(nn.Flatten(), layers[0], nn.ReLU(), layers[1], nn.ReLU(), layers[2])


def arrange(split, width, layout_seed, device):
    """Use exactly the same permutation on both sides of a split.

    LLM-assisted: Codex wrote this function.
    """
    X, V, y, v = split
    order = patch_order(width, layout_seed)
    X = torch.as_tensor(X[:, order].copy(), dtype=torch.float32, device=device)
    V = torch.as_tensor(V[:, order].copy(), dtype=torch.float32, device=device)
    labels = torch.as_tensor(y, dtype=torch.long, device=device)
    return X.reshape(-1, 1, 28, 28), V.reshape(-1, 1, 28, 28), labels, v


@torch.no_grad()
def predict(model, images):
    """Evaluate with dropout switched off.

    LLM-assisted: Codex wrote this function.
    """
    model.eval()
    scores = torch.cat([model(batch) for batch in images.split(2000)])
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite scores")
    return scores.argmax(dim=1).cpu().numpy()


def run(inputs, name, seed, lr, dropout, epochs):
    """Restart the weights and batch order for each comparison.

    LLM-assisted: Codex wrote this function.
    """
    X, V, y, v = inputs
    torch.manual_seed(seed)
    model = cnn(10, dropout) if name == "cnn" else dense(seed)
    model.to(X.device)
    start = time.perf_counter()
    fit_batches(model, X, y, lr, epochs, 128)
    seconds = time.perf_counter() - start
    fitted = predict(model, X[:10_000])
    predicted = predict(model, V)
    return dict(model=name, seed=seed, lr=lr, dropout=dropout, epochs=epochs,
                training=np.mean(fitted == y[:10_000].cpu().numpy()),
                validation=np.mean(predicted == v), seconds=seconds,
                confusion=confusion_matrix(v, predicted, labels=np.arange(10)))



def tune(inputs):
    """Compare 12 settings using four training trajectories.

    LLM-assisted: Codex wrote this function.
    """
    X, V, y, v = inputs
    trials = []
    for lr in (0.001, 0.003):
        for dropout in (0.0, 0.5):
            torch.manual_seed(2029)
            model = cnn(10, dropout).to(X.device)
            epoch = 0

            def checkpoint():
                """Three candidate stopping times per trajectory.

                LLM-assisted: Codex wrote this function.
                """
                nonlocal epoch
                epoch += 1
                if epoch in (10, 19, 30):
                    accuracy = np.mean(predict(model, V) == v)
                    trials.append(dict(lr=lr, dropout=dropout, epochs=epoch, accuracy=accuracy))

            fit_batches(model, X, y, lr, 30, 128, checkpoint)
    best = max(trials, key=lambda trial: (trial["accuracy"], -trial["epochs"]))
    return trials, {k: best[k] for k in CNN}


def study():
    """Save each completed fit. Never use the official test set.

    LLM-assisted: Codex wrote this function.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    split = data.fit_validation()
    X, V, y, v = split
    inner = train_test_split(X, y, test_size=10_000, stratify=y, random_state=2029)
    results = dict(device=device, torch=str(torch.__version__), fit=len(X), validation=len(V),
                   search=[], runs=[])
    if device == "cuda":
        results["gpu"] = torch.cuda.get_device_name()
    print(device, len(X), len(V), flush=True)

    for width in WIDTHS:
        seeds = (None,) if width == 28 else LAYOUT_SEEDS
        for layout in seeds:
            inputs = arrange(split, width, layout, device)
            settings = [("cnn", CNN, "fixed")]
            if width in (1, 28):
                settings.append(("dense", DENSE, "fixed"))
            if width == 28 or (width == 1 and layout == LAYOUT_SEEDS[0]):
                trials, chosen = tune(arrange(inner, width, layout, device))
                results["search"].append(dict(width=width, layout=layout, trials=trials,
                                              chosen=chosen))
                print("Search", width, chosen, flush=True)
                if chosen != CNN:
                    settings.append(("cnn", chosen, "tuned"))
            for name, params, schedule in settings:
                for seed in MODEL_SEEDS:
                    row = run(inputs, name, seed, **params)
                    row.update(width=width, layout=layout, schedule=schedule)
                    results["runs"].append(row)
                    save_results("layouts", results)
                    print(name, schedule, width, layout, seed,
                          f'{row["validation"]:.4f}', round(row["seconds"], 1), flush=True)


if __name__ == "__main__":
    study()
