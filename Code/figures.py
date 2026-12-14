"""
All figures of the report, drawn from the files in results/ and the images used as illustrations.

    python figures.py            draws every figure
    python figures.py roc_curves ...    draws the named figures only

A model has the same colour and marker in every figure. Classes are drawn in CLASS_ORDER, which
puts the four upper-body garments first and the three kinds of footwear last, so that the
groups of classes that get confused sit next to each other.

LLM-assisted
------------
Code level 4. Claude Code wrote most of this module; Codex revised it and added several figures.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Rectangle

import data
import metrics
from evaluation import (CLASS_NAMES, CLASS_ORDER, CNN_REFERENCES, ORDER, PUBLISHED, SHORT,
                        correct_matrix, final, layout_scores)
from layouts import LAYOUT_SEEDS, WIDTHS, patch_order
from models import MODELS
from plot_style import BLUES, COLORS, DOUBLE, GREY, INK, SINGLE, load_results, save, set_style

COLOR = dict(zip(ORDER, COLORS))
MARKER = dict(zip(ORDER, "osD^v"))
LINE_STYLE = dict(zip(ORDER, ["--", "-.", ":", (0, (4, 1)), "-"]))
TOPS, FOOTWEAR = data.UPPER_BODY, [5, 7, 9]

# two hues around a neutral midpoint, for quantities with a sign
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#184f95", "#f0efea", "#b3261e"])


def picture(ax, image, cmap="gray_r", **options):
    """Draw 784 numbers (or a 2D array) as a picture without axes.

    LLM-assisted: Claude Code wrote this function and Codex revised it.
    """
    ax.imshow(np.reshape(image, (28, 28)) if np.size(image) == 784 else image, cmap=cmap, **options)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def symmetric(values):
    """Colour limits that put zero at the neutral midpoint of the diverging map.

    The limit is the 99th percentile of |values|, so that a few extreme values do not fade the rest.

    LLM-assisted: Claude Code wrote this function and Codex revised it.
    """
    limit = np.percentile(np.abs(values), 99)
    return {"vmin": -limit, "vmax": limit}


def apart(heights, gap):
    """The heights moved as little as needed, in their own order, to be at least gap apart.

    LLM-assisted: Claude Code wrote this function and Codex revised it.
    """
    order = np.argsort(heights)
    placed = np.array(heights, dtype=float)
    for lower, upper in zip(order, order[1:]):
        placed[upper] = max(placed[upper], placed[lower] + gap)
    return placed


# ----------------------------------------------------------------------------------------------
# The data
# ----------------------------------------------------------------------------------------------
def data_examples():
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    X, y = data.load_train()
    fig, axes = plt.subplots(3, 10, figsize=(DOUBLE, 2.1))
    for column, k in enumerate(CLASS_ORDER):
        for row, image in enumerate(X[y == k][:3]):
            picture(axes[row, column], image)
        axes[0, column].set_title(data.CLASSES[k], fontsize=7)
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    save(fig, "data_examples")


# ----------------------------------------------------------------------------------------------
# Model selection
# ----------------------------------------------------------------------------------------------
def tick(value):
    """Short label for a grid value: 0.25 and 28 as they are, 0.0003 as 3 x 10^-4.

    LLM-assisted: Claude Code wrote this function and Codex revised it.
    """
    if value == 0 or value >= 0.05:
        return f"{value:g}"
    mantissa, exponent = f"{value:.0e}".split("e")
    power = f"10^{{{int(exponent)}}}"
    return f"${power}$" if mantissa == "1" else rf"${mantissa}{{\cdot}}{power}$"


def search_maps():
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 4.15))
    for ax, name in zip(axes.flat, ORDER):
        result = load_results(f"search_{name}")
        (rows, row_values), (columns, column_values) = result["axes"].items()
        accuracy, se = np.array(result["validation"]), np.array(result["se"])
        best = np.unravel_index(accuracy.argmax(), accuracy.shape)
        lowest = max(accuracy.min(), accuracy.max() - 0.04)  # cells further below the best share one shade
        ax.imshow(accuracy, cmap=BLUES, vmin=lowest, vmax=accuracy.max(), aspect="auto")
        for (i, j), value in np.ndenumerate(accuracy):
            dark = value - lowest > 0.5 * (accuracy.max() - lowest)
            ax.text(j, i, f"{100 * value:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if dark else INK)
            if value >= accuracy[best] - se[best]:  # as good as the best cell within one standard error
                ax.add_patch(Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, ec=INK, lw=0.7, ls=":"))
        ax.add_patch(Rectangle((best[1] - 0.46, best[0] - 0.46), 0.92, 0.92, fill=False, ec=INK, lw=1.4))
        ax.set_xticks(range(len(column_values)), [tick(v) for v in column_values])
        ax.set_yticks(range(len(row_values)), [tick(v) for v in row_values])
        ax.set_xlabel(MODELS[name]["names"][columns])
        ax.set_ylabel(MODELS[name]["names"][rows])
        ax.set_title(MODELS[name]["label"])
        ax.grid(False)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.0, 0.75, "Cell: mean accuracy (%) over 5 folds\n\nSolid frame: highest mean\n\n"
                       "Dotted frame: within one standard\nerror of the highest mean", va="top", fontsize=7)
    fig.tight_layout()
    save(fig, "search_maps")


def training_history():
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    fig, ax = plt.subplots(figsize=(SINGLE, 2.35))
    for name in ("logistic", "ffnn", "cnn"):
        result = load_results(f"history_{name}")
        training, validation = 100 * np.array(result["training"]), 100 * np.array(result["validation"])
        epochs = np.arange(1, len(validation) + 1)
        ax.plot(epochs, training, color=COLOR[name], lw=0.9, ls="--")
        ax.plot(epochs, validation, color=COLOR[name], marker=MARKER[name], markevery=3)
        chosen = result["epochs"]
        ax.plot(chosen, validation[chosen - 1], "o", ms=8, mfc="none", mec=INK, mew=0.9)
        ax.annotate(SHORT[name], (epochs[-1], validation[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=7)
    ax.plot([], [], color=GREY, label="validation images")
    ax.plot([], [], color=GREY, lw=0.9, ls="--", label="training images")
    ax.plot([], [], "o", ms=8, mfc="none", mec=INK, mew=0.9, label="epochs kept")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(bottom=79)  # room for the legend below the curves
    ax.legend(loc="lower right")
    ax.margins(x=0.12)
    save(fig, "training_history")


# ----------------------------------------------------------------------------------------------
# What limits each model
# ----------------------------------------------------------------------------------------------
def runs_by_size(name, key, shuffled=False):
    """Sizes with the mean, lowest and highest value of key (in percent) over the repeats.

    LLM-assisted: Claude Code wrote this function and Codex revised it.
    """
    runs = [r for r in load_results(f"curves_{name}")["runs"] if r["shuffled"] == shuffled]
    sizes = sorted({r["n"] for r in runs})
    values = 100 * np.array([[r[key] for r in runs if r["n"] == n] for n in sizes])
    return np.array(sizes), values.mean(axis=1), values.min(axis=1), values.max(axis=1)


def learning_curves():
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(DOUBLE, 2.7))
    ends = apart([runs_by_size(name, "validation")[1][-1] for name in ORDER], gap=1.2)  # label heights
    for name, end in zip(ORDER, ends):
        sizes, validation, low, high = runs_by_size(name, "validation")
        _, training, _, _ = runs_by_size(name, "training")
        style = dict(color=COLOR[name], marker=MARKER[name])
        left.plot(sizes, validation, **style)
        left.fill_between(sizes, low, high, color=COLOR[name], alpha=0.2, lw=0)
        left.annotate(SHORT[name], (sizes[-1], end), xytext=(5, 0), textcoords="offset points",
                      va="center", fontsize=7)
        right.plot(sizes, training - validation, label=SHORT[name], **style)
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xlabel("Number of training images")
    left.set_ylabel("Validation accuracy (%)")
    left.margins(x=0.14)
    right.set_ylabel("Training minus validation (points)")
    right.legend(loc="upper right", fontsize=6.1)
    left.set_title("(a)", loc="left")
    right.set_title("(b)", loc="left")
    fig.tight_layout()
    save(fig, "learning_curves")


def pixel_controls(ax):
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    for row, name in enumerate(ORDER):
        runs = load_results(f"curves_{name}")["runs"]
        size = max(r["n"] for r in runs)
        original = [100 * r["validation"] for r in runs if r["n"] == size and not r["shuffled"]]
        shuffled = [100 * r["validation"] for r in runs if r["shuffled"]]
        a, b = np.mean(original), np.mean(shuffled)
        ax.plot([a, b], [row - 0.14, row + 0.14], color=COLOR[name], lw=1.2, zorder=1)
        ax.errorbar(a, row - 0.14, xerr=[[a - min(original)], [max(original) - a]], fmt=MARKER[name], color=COLOR[name],
                    ms=5, capsize=2)
        ax.errorbar(b, row + 0.14, xerr=[[b - min(shuffled)], [max(shuffled) - b]], fmt=MARKER[name], color=COLOR[name],
                    ms=5, capsize=2, mfc="white")
        change = f"{b - a:+.1f}".replace("-", "\N{MINUS SIGN}") if abs(b - a) >= 0.05 else "0.0"
        ax.annotate(change, (max(original + shuffled), row), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=7)
    ax.plot([], [], "o", color=GREY, label="original images")
    ax.plot([], [], "o", color=GREY, mfc="white", label="pixels shuffled")
    ax.set_yticks(range(len(ORDER)), [SHORT[name] for name in ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("(a) Validation accuracy (%)")
    ax.margins(x=0.15, y=0.15)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)


def pixel_shuffle():
    """Show each patch size and separate layout and seed variation.

    LLM-assisted: Codex wrote this function.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(DOUBLE, 2.55))
    fig.subplots_adjust(left=0.10, right=0.99, wspace=0.32, bottom=0.18, top=0.79)
    pixel_controls(left)
    runs = load_results("layouts")["runs"]
    widths = sorted(WIDTHS)
    image = data.load_train()[0][0]
    for i, width in enumerate(widths):
        tile = right.inset_axes([(i + 0.07) / 6, 1.03, 0.86 / 6, 0.27])
        picture(tile, image[patch_order(width, LAYOUT_SEEDS[0])], interpolation="nearest")
        seeds = [None] if width == 28 else LAYOUT_SEEDS
        offsets = [0] if width == 28 else [-0.18, 0, 0.18]
        for seed, dx in zip(seeds, offsets):
            values = layout_scores(runs, width, seed)[:, 1]
            mid = values.mean()
            right.errorbar(i + dx, mid, yerr=[[mid - values.min()], [values.max() - mid]],
                           fmt=MARKER["cnn"], color=COLOR["cnn"], mec=INK, mew=0.5, capsize=2)
    right.set_xlim(-0.5, 5.5)
    right.set_xticks(range(len(widths)), widths)
    right.set_xlabel("(b) Width of each square (pixels)")
    right.set_ylabel("CNN validation accuracy (%)")
    save(fig, "pixel_shuffle")


def tree_curves():
    """The two training-only tree diagnostics.

    LLM-assisted: Codex wrote this function.
    """
    runs = load_results("forest_check")["runs"]
    sizes = [s["trees"] for s in runs[0]["scores"]]
    scores = 100 * np.array([[s["accuracy"] for s in run["scores"]] for run in runs])
    fig, (forest, boost) = plt.subplots(1, 2, figsize=(DOUBLE, 2.25))
    forest.plot(sizes, scores.mean(axis=0), "o-", color=COLOR["forest"])
    forest.fill_between(sizes, scores.min(axis=0), scores.max(axis=0), color=COLOR["forest"], alpha=0.25)
    forest.set_xscale("log")
    forest.set_xticks([1, 5, 10, 25, 50, 100, 300], ["1", "5", "10", "25", "50", "100", "300"])
    forest.set_xlabel("Trees averaged")
    forest.set_ylabel("Validation accuracy (%)")
    forest.set_title("(a) Random forest", loc="left")
    history = load_results("history_boosting")
    for part, style, label in [("training", "--", "training images"), ("validation", "-", "early-stopping images")]:
        boost.plot(history[part + "_loss"], style, color=COLOR["boosting"], label=label)
    boost.set_yscale("log")
    boost.set_xlabel("Boosting rounds")
    boost.set_ylabel("Log loss")
    boost.set_title("(b) Gradient boosting", loc="left")
    boost.legend(loc="upper right")
    fig.tight_layout()
    save(fig, "tree_curves")


# ----------------------------------------------------------------------------------------------
# Results on the test set
# ----------------------------------------------------------------------------------------------
def ranking_and_cost():
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(DOUBLE, 2.5), width_ratios=[1.25, 1])
    for row, name in enumerate(ORDER):
        result = final(name)
        accuracy, se = 100 * np.array(metrics.accuracy_se(result["predictions"] == result["labels"]))
        left.errorbar(accuracy, row, xerr=2 * se, fmt=MARKER[name], color=COLOR[name], ms=5, capsize=2.5)
        if name in PUBLISHED:
            left.plot(100 * PUBLISHED[name], row, "D", ms=4.5, mfc="white", mec=GREY)
        else:
            left.plot(100 * np.array(CNN_REFERENCES), [row, row], "D", color=GREY, ms=4.5, mfc="white")
        right.plot(result["fit_seconds"], accuracy, MARKER[name], color=COLOR[name], ms=6)
        side = -1 if name == "boosting" else 1  # boosting and the FFNN lie close: labels on opposite sides
        right.annotate(SHORT[name], (result["fit_seconds"], accuracy), xytext=(7 * side, 0),
                       textcoords="offset points", va="center", ha="left" if side == 1 else "right", fontsize=6.5)
    left.errorbar([], [], xerr=[], fmt="o", color=GREY, capsize=2.5, label=r"this work, $\pm$2 standard errors")
    left.plot([], [], "D", ms=4.5, mfc="white", mec=GREY, label="published")
    left.set_yticks(range(len(ORDER)), [SHORT[name] for name in ORDER])
    left.invert_yaxis()
    left.margins(y=0.2)
    left.set_xlabel("Test accuracy (%)")
    left.legend(loc="lower center", bbox_to_anchor=(0.6, 1.0), ncols=2)
    right.set_xscale("log")
    right.margins(x=0.25, y=0.12)
    right.set_xlabel("Time to fit the final model (s)")
    right.set_ylabel("Test accuracy (%)")
    right.set_title("Fitting cost", loc="left")
    fig.tight_layout()
    save(fig, "ranking_and_cost")


def confusion_matrices():
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    draw_matrices(["logistic", "cnn"], "confusion_matrices")
    draw_matrices(["ffnn", "forest", "boosting"], "other_matrices")


def draw_matrices(names, filename):
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    compact = len(names) == 3
    fig, axes = plt.subplots(1, len(names), figsize=(DOUBLE, 2.6 if compact else 3.25), sharey=True)
    for ax, name in zip(axes, names):
        result = final(name)
        confusion = metrics.class_report(result["labels"], result["predictions"])["confusion"]
        percent = 100 * confusion[np.ix_(CLASS_ORDER, CLASS_ORDER)] / confusion.sum(axis=1)[CLASS_ORDER, None]
        ax.imshow(percent, cmap=BLUES, norm=PowerNorm(0.5, vmin=0, vmax=100))
        for (i, j), value in np.ndenumerate(percent):
            if round(value) > 0:
                ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=5.4 if compact else 6.7,
                        color="white" if value > 40 else INK)
        for start, size in ((0, len(TOPS)), (7, len(FOOTWEAR))):  # the two groups that look alike
            ax.add_patch(Rectangle((start - 0.5, start - 0.5), size, size, fill=False, ec=INK, lw=1.2))
        ax.set_xticks(range(10), CLASS_NAMES, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.2)
        ax.set_yticks(range(10), CLASS_NAMES)
        ax.set_xlabel("Predicted class")
        ax.set_title(MODELS[name]["label"])
        ax.grid(False)
    axes[0].set_ylabel("True class")
    fig.tight_layout()
    save(fig, filename)


def error_blocks():
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    fig, ax = plt.subplots(figsize=(SINGLE, 2.0))
    parts = ["between upper-body garments", "between footwear", "all other errors"]
    shades = [BLUES(0.95), BLUES(0.55), BLUES(0.15)]
    for row, name in enumerate(ORDER):
        result = final(name)
        confusion = metrics.class_report(result["labels"], result["predictions"])["confusion"]
        errors = confusion.sum() - np.trace(confusion)
        counts = [errors * metrics.share_inside(confusion, TOPS), errors * metrics.share_inside(confusion, FOOTWEAR)]
        counts.append(errors - sum(counts))
        left = 0
        for count, shade, part in zip(counts, shades, parts):
            ax.barh(row, count, left=left, color=shade, edgecolor="white", lw=1.0, height=0.7,
                    label=part if row == 0 else None)
            left += count
        ax.annotate(f"{errors:.0f}", (left, row), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_yticks(range(len(ORDER)), [MODELS[name]["label"] for name in ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("Misclassified test images (of 10 000)")
    ax.set_axisbelow(True)  # bars in front of the grid
    ax.margins(x=0.1)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.35, 1.0), ncols=2)
    save(fig, "error_blocks")


def per_class_f1():
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    fig, ax = plt.subplots(figsize=(SINGLE, 2.9))
    for name in ORDER:
        result = final(name)
        f1 = metrics.class_report(result["labels"], result["predictions"])["f1"][CLASS_ORDER]
        ax.plot(f1, range(10), MARKER[name], color=COLOR[name], ms=4.5, alpha=0.9, label=SHORT[name])
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.invert_yaxis()
    ax.set_xlabel(r"$F_1$ score on the test images")
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncols=5, columnspacing=0.8, handletextpad=0.1)
    save(fig, "per_class_f1")


def roc_curves():
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    curves = {}
    for name in ORDER:
        result = final(name)
        curves[name] = metrics.roc_one_vs_rest(result["labels"], result["probabilities"])
    fig, axes = plt.subplots(2, 5, figsize=(DOUBLE, 3.15), sharex=True, sharey=True)
    for ax, k in zip(axes.flat, CLASS_ORDER):
        for name, roc in curves.items():
            ax.plot(roc["fpr"][k], roc["tpr"][k], color=COLOR[name], label=SHORT[name], lw=1.05,
                    ls=LINE_STYLE[name])
        ax.set_title(data.CLASSES[k], pad=3)
        ax.set_xlim(-0.004, 0.20)
        ax.set_ylim(0.45, 1.012)
        ax.set_xticks([0, 0.1, 0.2])
        ax.set_yticks([0.5, 0.75, 1.0])
    fig.text(0.51, 0.125, "False positive rate", ha="center")
    fig.text(0.013, 0.59, "True positive rate", va="center", rotation=90)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncols=5, fontsize=7.5)
    fig.subplots_adjust(left=0.083, bottom=0.24, top=0.92, right=0.98, wspace=0.21, hspace=0.38)
    save(fig, "roc_curves")


# ----------------------------------------------------------------------------------------------
# Do the models fail on the same images?
# ----------------------------------------------------------------------------------------------
def error_overlap():
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    correct, labels = correct_matrix()
    wrong = metrics.times_wrong(correct)
    top = np.isin(labels, TOPS)
    counts = np.arange(1, len(ORDER) + 1)
    fig, ax = plt.subplots(figsize=(SINGLE, 2.3))
    tops = [np.sum((wrong == k) & top) for k in counts]
    others = [np.sum((wrong == k) & ~top) for k in counts]
    ax.bar(counts, tops, color=BLUES(0.95), edgecolor="white", label="upper-body garments")
    ax.bar(counts, others, bottom=tops, color=BLUES(0.3), edgecolor="white", label="other classes")
    for k, total in zip(counts, np.add(tops, others)):
        ax.annotate(f"{total}", (k, total), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xlabel("Number of the five models that misclassify the image")
    ax.set_ylabel("Test images")
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    ax.legend(title=f"{np.sum(wrong == 0)} images: no model is wrong")
    ax.margins(y=0.12)
    save(fig, "error_overlap")


def hard_images():
    """The first 16 test images that all five models misclassify, with the most common wrong answer.

    LLM-assisted: Claude Code wrote this function and Codex revised it.
    """
    correct, labels = correct_matrix()
    predictions = np.array([final(name)["predictions"] for name in ORDER])
    X_test, y_test = data.load_test()
    if not np.array_equal(labels, y_test):
        raise ValueError("Saved labels and the displayed images are out of order")
    hard = np.flatnonzero(metrics.times_wrong(correct) == len(ORDER))[:16]
    fig, axes = plt.subplots(2, 8, figsize=(DOUBLE, 2.5))
    for ax, index in zip(axes.flat, hard):
        picture(ax, X_test[index])
        answer = np.bincount(predictions[:, index], minlength=10).argmax()
        ax.set_title(f"{data.CLASSES[labels[index]]}\n" + r"$\rightarrow$ " + data.CLASSES[answer], fontsize=6.5)
    fig.tight_layout()
    save(fig, "hard_images")


# ----------------------------------------------------------------------------------------------
# What the models have learned
# ----------------------------------------------------------------------------------------------
def inner_workings():
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    weights = final("logistic")["weights"]
    cnn = final("cnn")
    fig, axes = plt.subplots(2, 6, figsize=(DOUBLE, 2.7))
    for ax, k in zip(axes[0], [0, 6, 2, 4, 1, 9]):
        picture(ax, weights[k], cmap=DIVERGING, **symmetric(weights))
        ax.set_title(data.CLASSES[k], fontsize=7)
    axes[0, 0].set_ylabel("Logistic\nweights", fontsize=7)

    picture(axes[1, 0], final("forest")["importances"], cmap=BLUES)
    axes[1, 0].set_title("Forest Gini", fontsize=7)
    picture(axes[1, 1], np.array(load_results("boosting_check")["gain"]), cmap=BLUES)
    axes[1, 1].set_title("Boosting gain", fontsize=7)
    filters = cnn["filters"]  # 16 filters of 3 x 3, laid out as a 4 x 4 mosaic with gaps
    mosaic = np.full((4 * 4 - 1, 4 * 4 - 1), np.nan)
    for n, kernel in enumerate(filters):
        r, c = divmod(n, 4)
        mosaic[4 * r:4 * r + 3, 4 * c:4 * c + 3] = kernel
    picture(axes[1, 2], mosaic, cmap=DIVERGING, **symmetric(filters))
    axes[1, 2].set_title("CNN filters", fontsize=7)
    X, _ = data.load_train()
    picture(axes[1, 3], X[0])
    axes[1, 3].set_title("Input", fontsize=7)
    strongest = np.argsort(-cnn["feature_maps"][0].sum(axis=(1, 2)))[:2]
    for ax, n in zip(axes[1, 4:], strongest):
        picture(ax, cnn["feature_maps"][0, n])
        ax.set_title(f"Feature map {n + 1}", fontsize=7)
    fig.tight_layout()
    save(fig, "inner_workings")


FIGURES = [data_examples, search_maps, training_history, tree_curves, learning_curves, pixel_shuffle, ranking_and_cost,
           confusion_matrices, error_blocks, per_class_f1, roc_curves, error_overlap, hard_images, inner_workings]

if __name__ == "__main__":
    set_style()
    wanted = sys.argv[1:]
    for figure in FIGURES:
        if not wanted or figure.__name__ in wanted:
            figure()
            print("drew", figure.__name__)

