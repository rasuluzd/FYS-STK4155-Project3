"""Regenerate LaTeX tables from saved results.

LLM-assisted
------------
Code level 4. Claude Code wrote this module and Codex revised it.
"""

import numpy as np

import data
import metrics
from evaluation import CLASS_ORDER, ORDER, SHORT, final, layout_scores, paired_runs
from layouts import CNN, LAYOUT_SEEDS
from plot_style import ROOT, load_results

FOLDER = ROOT / "report" / "tables"


def write(name, header, rows, columns=None):
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    columns = columns or "l" + "r" * (len(header) - 1)
    lines = [r"\begin{ruledtabular}", r"\begin{tabular}{" + columns + "}",
             " & ".join(header) + r" \\ \hline"]
    for row in rows:
        lines.append(" & ".join(row) + r" \\" if row else r"\hline")
    lines.extend([r"\end{tabular}", r"\end{ruledtabular}", ""])
    FOLDER.mkdir(exist_ok=True)
    table = "\n".join(lines)
    (FOLDER / f"{name}.tex").write_text(table, encoding="utf-8")
    print(table)


def percent(value, error=None):
    """LLM-assisted: Claude Code wrote this function."""
    if error is None:
        return f"{100 * value:.2f}"
    return f"${100 * value:.2f} \\pm {100 * error:.2f}$"


def selection():
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    symbols = {"gamma": r"\eta", "lam": r"\lambda", "lr": r"\eta", "dropout": "q",
               "max_features": "m", "min_samples_leaf": "s", "learning_rate": r"\nu", "max_depth": "d"}
    rows = []
    for name in ORDER:
        search = load_results(f"search_{name}")
        params = search["chosen"]
        i, j = [values.index(params[key]) for key, values in search["axes"].items()]
        settings = ", ".join(f"${symbols[key]}={value:g}$" for key, value in params.items())
        if name == "boosting":
            length = f"{load_results('boosting_check')['rounds']} rounds"
        elif name == "forest":
            length = "300 trees"
        else:
            length = f"{load_results(f'history_{name}')['epochs']} epochs"
        rows.append([SHORT[name], settings, percent(search["training"][i][j]),
                     percent(search["validation"][i][j], search["se"][i][j]), length])
    write("selection", ["Model", "Selected settings", r"Training folds (\%)", r"Held-out fold (\%)", "Final length"],
          rows)


def layouts():
    """Separate the fixed settings from the two new searches.

    LLM-assisted: Codex wrote this function.
    """
    study = load_results("layouts")
    runs = study["runs"]
    rows = []
    for key in (None, *LAYOUT_SEEDS):
        width = 28 if key is None else 1
        name = "Original" if key is None else f"Shuffle {LAYOUT_SEEDS.index(key) + 1}"
        cnn = layout_scores(runs, width, key).mean(axis=0)
        dense = layout_scores(runs, width, key, "dense")[:, 1].mean()
        rows.append([name, *(f"{x:.2f}" for x in cnn), f"{dense:.2f}"])
    rows.append([])
    for search in study["search"]:
        key = search["layout"]
        name = "Original, tuned" if key is None else f"Shuffle {LAYOUT_SEEDS.index(key) + 1}, tuned"
        schedule = "fixed" if search["chosen"] == CNN else "tuned"
        cnn = layout_scores(runs, search["width"], key, schedule=schedule).mean(axis=0)
        rows.append([name, *(f"{x:.2f}" for x in cnn), "---"])
    write("layouts", ["Layout", "CNN train.", "CNN val.", "Shirts", "FFNN val."], rows)


def results():
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    rows = []
    for name in ORDER:
        run = final(name)
        p, se = metrics.accuracy_se(run["predictions"] == run["labels"])
        scores = metrics.class_report(run["labels"], run["predictions"])
        auc = metrics.roc_one_vs_rest(run["labels"], run["probabilities"])["auc"]
        units = "nodes" if name in ("forest", "boosting") else "param."
        size = f"{run['parameters']:,}".replace(",", r"\,")
        rows.append([SHORT[name], f"{size} {units}", f"{run['fit_seconds']:.1f}",
                     percent(run["training_accuracy"]), percent(p, se),
                     f"{np.mean(scores['f1']):.3f}", f"{np.mean(auc):.4f}"])
    write("results", ["Model", "Size", "Time (s)", r"Training (\%)", r"Test (\%)", r"Macro $F_1$", "Mean AUC"], rows)


def differences():
    """LLM-assisted: Claude Code wrote this function and Codex revised it."""
    runs = paired_runs()
    correct = {name: run["predictions"] == run["labels"] for name, run in runs.items()}
    pairs = [("cnn", "logistic"), ("cnn", "ffnn"), ("cnn", "boosting"),
             ("boosting", "ffnn"), ("ffnn", "forest"), ("forest", "logistic")]
    rows = []
    for left, right in pairs:
        a, b = correct[left], correct[right]
        delta, se = metrics.paired_difference(a, b)
        low, high = 100 * np.array([delta - 1.96 * se, delta + 1.96 * se])
        rows.append([f"{SHORT[left]} $-$ {SHORT[right]}", str(np.sum(a & ~b)), str(np.sum(b & ~a)),
                     percent(delta, se), f"$[{low:.2f}, {high:.2f}]$"])
    write("differences", ["A minus B", "A only", "B only", "Gap (points)", r"95\% interval"], rows)


def classes():
    """LLM-assisted: Codex wrote this function."""
    reports = {}
    for name in ORDER:
        run = final(name)
        scores = metrics.class_report(run["labels"], run["predictions"])
        scores["auc"] = metrics.roc_one_vs_rest(run["labels"], run["probabilities"])["auc"]
        reports[name] = scores

    models = [SHORT[name] for name in ORDER]
    header = ["Precision", *models, "Recall", *models]
    rows = []
    for left, right in [("precision", "recall"), ("f1", "auc")]:
        if left == "f1":
            rows.extend([None, ["$F_1$", *models, "AUC", *models], None])
        for k in CLASS_ORDER:
            row = []
            for metric in (left, right):
                digits = 4 if metric == "auc" else 3
                row.append(data.CLASSES[k])
                row.extend(f"{reports[name][metric][k]:.{digits}f}" for name in ORDER)
            rows.append(row)
    write("classes", header, rows, columns=r"lrrrrr@{\hspace{1.8em}}lrrrrr")


if __name__ == "__main__":
    selection()
    layouts()
    results()
    differences()
    classes()
