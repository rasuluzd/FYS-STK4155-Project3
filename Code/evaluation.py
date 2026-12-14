"""Read and check the saved test and validation runs. No model fitting here.

LLM-assisted
------------
Code level 4. Codex wrote this module, partly from code by Claude Code.
Tested in tests/test_results.py.
"""

import numpy as np

import data
import metrics
from plot_style import RESULTS_DIR, load_results

ORDER = ["logistic", "ffnn", "forest", "boosting", "cnn"]
SHORT = dict(zip(ORDER, ["Logistic", "FFNN", "Forest", "Boosting", "CNN"]))
CLASS_ORDER = [0, 6, 2, 4, 3, 1, 8, 5, 7, 9]
CLASS_NAMES = [data.CLASSES[k] for k in CLASS_ORDER]

# Best value per family in Xiao et al. (2017), Table 3. Architectures and solvers differ.
PUBLISHED = {"logistic": 0.842, "ffnn": 0.871, "forest": 0.873, "boosting": 0.880}
# Two convolution-plus-pooling entries, listed with no preprocessing in the dataset repository.
CNN_REFERENCES = [0.876, 0.916]


def final(name):
    """Load a single archive and verify its predictions against the training log.

    LLM-assisted: Claude Code wrote this function and Codex revised it.
    """
    with np.load(RESULTS_DIR / f"final_{name}.npz") as archive:
        arrays = dict(archive)
    labels, prob = arrays["labels"], arrays["probabilities"]
    if labels.shape != (10_000,) or prob.shape != (10_000, len(data.CLASSES)):
        raise ValueError(f"{name}: unexpected Fashion-MNIST shapes")
    if not np.allclose(prob.sum(axis=1), 1.0, atol=1e-6) or prob.min() < 0 or prob.max() > 1.000001:
        raise ValueError(f"{name}: invalid probabilities")
    summary = load_results(f"final_{name}")
    pred = prob.argmax(axis=1)
    if np.mean(pred == labels) != summary["test_accuracy"]:
        raise ValueError(f"{name}: accuracy differs from the saved log")
    return {**summary, **arrays, "predictions": pred}


def paired_runs():
    """A paired comparison requires the same observations in the same order.

    LLM-assisted: Claude Code wrote this function and Codex revised it.
    """
    runs = {name: final(name) for name in ORDER}
    reference = runs["logistic"]["labels"]
    if any(not np.array_equal(r["labels"], reference) for r in runs.values()):
        raise ValueError("Test labels are not in the same order")
    return runs


def correct_matrix():
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    runs = paired_runs()
    y = runs["logistic"]["labels"]
    return np.array([r["predictions"] == y for r in runs.values()]), y


def analyse():
    """Print the comparisons used in the paper, including exploratory diagnostics.

    LLM-assisted: Codex wrote this function.
    """
    runs = paired_runs()
    correct, labels = correct_matrix()
    scores = dict(zip(ORDER, correct))
    wrong = metrics.times_wrong(correct)
    answers = np.array([run["predictions"] for run in runs.values()])
    unanimous = (answers == answers[0]).all(axis=0)
    print("Images missed by 0 through 5 classifiers:", np.bincount(wrong))
    print("Missed by all, same answer:", np.sum((wrong == 5) & unanimous))
    print("Missed by all, by true class:", np.bincount(labels[wrong == 5], minlength=10))
    for name, run in runs.items():
        report = metrics.class_report(labels, run["predictions"])
        print(name, "upper-body share of errors:", metrics.share_inside(report["confusion"], data.UPPER_BODY))
        cm = report["confusion"]
        print("  Missed shirts and other items called shirts:", cm[6].sum() - cm[6, 6],
              cm[:, 6].sum() - cm[6, 6])
        print("  Shirt to T-shirt and reverse:", cm[6, 0], cm[0, 6])
        print("  Shirt AUCs (all, similar garments, remaining classes):",
              metrics.shirt_aucs(labels, run["probabilities"], data.UPPER_BODY))
    for left, right in [("cnn", "boosting"), ("boosting", "ffnn"), ("cnn", "logistic")]:
        a, b = scores[left], scores[right]
        wins = np.bincount(labels[a & ~b], minlength=10)
        losses = np.bincount(labels[b & ~a], minlength=10)
        print(left, "minus", right, "net correct by true class:", wins - losses)
    for group, mask in [("shirts", labels == 6), ("other labels", labels != 6)]:
        a, b = scores["cnn"][mask], scores["boosting"][mask]
        gap, error = metrics.paired_difference(a, b)
        print(group, "CNN only / boosting only:", np.sum(a & ~b), np.sum(b & ~a),
              f"({100*gap:.2f} +/- {100*error:.2f} points)")


def original_shuffle():
    """Compare matching model seeds in the original CPU runs.

    LLM-assisted: Codex wrote this function.
    """
    scores = {}
    print("CPU runs. Accuracy in %, changes in percentage points")
    for name in ORDER:
        runs = load_results(f"curves_{name}")["runs"]
        paired = {(r["repeat"], r["shuffled"]): r for r in runs if r["n"] == 50_000}
        for metric in ("training", "validation"):
            values = np.array([[paired[i, s][metric] for s in (False, True)] for i in range(3)])
            scores[name, metric] = 100 * values
            print(name, metric, "intact / shuffled", np.round(100 * values.mean(axis=0), 2),
                  "changes", np.round(100 * (values[:, 1] - values[:, 0]), 2))
    lead = scores["cnn", "validation"] - scores["ffnn", "validation"]
    print("Seed   CNN minus FFNN   intact   shuffled   change")
    for i, (a, b) in enumerate(lead):
        print(f"{2026+i:4d} {a:24.2f} {b:10.2f} {b-a:8.2f}")
    print("Mean lead", np.round(lead.mean(axis=0), 2), "mean change", round(np.mean(lead[:, 1]-lead[:, 0]), 2))


def layout_scores(runs, width, layout, model="cnn", schedule="fixed"):
    """Fit accuracy, validation accuracy and shirt recall, in seed order.

    LLM-assisted: Codex wrote this function.
    """
    group = [r for r in runs if r["width"] == width and r["layout"] == layout
             and r["model"] == model and r["schedule"] == schedule]
    group.sort(key=lambda r: r["seed"])
    if [r["seed"] for r in group] != [2026, 2027, 2028]:
        raise ValueError(f"Missing or repeated seeds for {model} {width} {layout} {schedule}")
    values = []
    for r in group:
        counts = np.array(r["confusion"])
        if not np.all(counts.sum(axis=1) == 1000) or counts.trace() != round(r["validation"] * 10_000):
            raise ValueError("Validation accuracy or class counts disagree with the confusion matrix")
        values.append([r["training"], r["validation"], counts[6, 6] / 1000])
    return 100 * np.array(values)


def analyse_layouts():
    """Keep layout and training variation separate.

    LLM-assisted: Codex wrote this function.
    """
    from layouts import CNN, LAYOUT_SEEDS, WIDTHS, patch_order, preserved_pairs

    study = load_results("layouts")
    runs = study["runs"]
    print("Validation study", study["device"], study["torch"])
    print("Width, layout, fraction of directed neighbours retained, fraction of pixels in place")
    for width in sorted(WIDTHS):
        for layout in ((None,) if width == 28 else LAYOUT_SEEDS):
            order = patch_order(width, layout)
            print(f"{width:5} {str(layout):>7}  {preserved_pairs(order):.4f}  "
                  f"{np.mean(order == np.arange(784)):.4f}")
    print("Model  width layout     fit  valid  shirts   change in accuracy for each training seed")
    for name in ("cnn", "dense"):
        intact = layout_scores(runs, 28, None, name)
        for width in (WIDTHS if name == "cnn" else (28, 1)):
            for layout in ((None,) if width == 28 else LAYOUT_SEEDS):
                values = layout_scores(runs, width, layout, name)
                fit, val, shirt = values.mean(axis=0)
                changes = values[:, 1] - intact[:, 1]
                print(f"{name:5s} {width:6} {str(layout):>6}  {fit:6.2f} {val:6.2f} {shirt:6.2f}   ",
                      np.round(changes, 2))

    print("CNN minus dense, points by model seed")
    for layout in (None, *LAYOUT_SEEDS):
        width = 28 if layout is None else 1
        cnn = layout_scores(runs, width, layout)
        dense = layout_scores(runs, width, layout, "dense")
        print(layout, np.round(cnn[:, 1] - dense[:, 1], 2))

    for search in study["search"]:
        w, key = search["width"], search["layout"]
        print("Inner search for width", w, "and layout", key)
        for t in search["trials"]:
            print(f'  rate {t["lr"]}, dropout {t["dropout"]}, epoch {t["epochs"]}: {100*t["accuracy"]:.2f}%')
        mode = "fixed" if search["chosen"] == CNN else "tuned"
        print("Selected", search["chosen"])
        schedules = ("fixed", "tuned") if mode == "tuned" else ("fixed",)
        for schedule in schedules:
            scores = layout_scores(runs, w, key, schedule=schedule)
            print(schedule, "validation (%)", np.round(scores[:, 1], 2), "mean", round(scores[:, 1].mean(), 2))


def compare_boosting_folds():
    """Compare two rates using the same five held-out folds.

    LLM-assisted: Codex wrote this function.
    """
    folds = np.array(load_results("boosting_rates")["fold_scores"])[:, 0, :]
    changes = 100 * (folds[1] - folds[0])
    print("Boosting, depth 6. Rate 0.10 minus 0.05 by fold (points)", np.round(changes, 2))
    print("Mean change and descriptive SE", round(changes.mean(), 2),
          round(changes.std(ddof=1) / np.sqrt(5), 2))


if __name__ == "__main__":
    analyse()
    original_shuffle()
    analyse_layouts()
    compare_boosting_folds()

