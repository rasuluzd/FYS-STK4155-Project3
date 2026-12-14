"""
Quality measures for the classifiers.

The confusion matrix, precision, recall, F1 and the ROC curves come from scikit-learn. The
functions written here are the ones scikit-learn does not have: the standard error of an
accuracy, the paired comparison of two models on the same images, and the two counts used to
ask whether the models fail on the same images.

LLM-assisted
------------
Tool: Claude Code and Codex (October-December 2026)
Code level: 2 (snippet)
Role: Suggested short snippets for the accuracy, paired and overlap measures.
Modifications: I wrote the functions around these suggestions and tested them in
tests/test_metrics.py and tests/test_results.py.
"""

import numpy as np
from sklearn.metrics import auc, confusion_matrix, precision_recall_fscore_support, roc_curve


def accuracy_se(correct):
    """Accuracy p and its binomial standard error sqrt(p(1-p)/n), from one True/False per image.

    LLM-assisted: Tool: Claude Code. Role: suggested the binomial standard-error formula.
    Modifications: I wrote and tested the function.
    """
    p = float(np.mean(correct))
    return p, float(np.sqrt(p * (1.0 - p) / len(correct)))


def paired_difference(correct_a, correct_b):
    """Accuracy of a minus accuracy of b on the same images, with its standard error.

    The two models are scored on the same images, so their errors are correlated. The
    difference is therefore the mean of d_i = a_i - b_i (each +1, 0 or -1), and its standard
    error is std(d)/sqrt(n). Positive covariance reduces the standard error relative to independent samples.

    LLM-assisted: Tool: Claude Code. Role: suggested the paired standard-error formula.
    Modifications: I wrote and tested the function.
    """
    d = np.asarray(correct_a, dtype=float) - np.asarray(correct_b, dtype=float)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def class_report(labels, predictions, n_classes=10):
    """Per-class precision, recall and F1, and the confusion matrix (rows: true class).

    LLM-assisted: Tool: Claude Code. Role: suggested wrapping the scikit-learn scores and confusion matrix.
    Modifications: I wrote and tested the function.
    """
    classes = np.arange(n_classes)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=classes, zero_division=0)
    return {"precision": precision, "recall": recall, "f1": f1,
            "confusion": confusion_matrix(labels, predictions, labels=classes)}


def roc_one_vs_rest(labels, probabilities):
    """One ROC curve per class (that class against the nine others): lists of fpr, tpr and AUC.

    LLM-assisted: Tool: Claude Code. Role: suggested the one-versus-rest ROC loop.
    Modifications: I wrote and tested the function.
    """
    curves = {"fpr": [], "tpr": [], "auc": []}
    for k in range(probabilities.shape[1]):
        fpr, tpr, _ = roc_curve(labels == k, probabilities[:, k])
        curves["fpr"].append(fpr)
        curves["tpr"].append(tpr)
        curves["auc"].append(float(auc(fpr, tpr)))
    return curves


def times_wrong(correct):
    """For each image, how many of the models misclassify it. correct has one row per model.

    LLM-assisted: Tool: Claude Code. Role: suggested counting misclassifications across models.
    Modifications: I wrote and tested the function.
    """
    return np.sum(~np.asarray(correct, dtype=bool), axis=0)


def share_inside(confusion, block):
    """Share of all errors where both the true and the predicted class belong to block.

    LLM-assisted: Tool: Claude Code. Role: suggested summing the errors inside a class block.
    Modifications: I wrote and tested the function.
    """
    errors = confusion - np.diag(np.diag(confusion))
    return float(errors[np.ix_(block, block)].sum() / errors.sum())


def shirt_aucs(labels, probabilities, upper_body):
    """Keep the original shirt scores and vary which negatives enter the ROC curve.

    LLM-assisted: Tool: Codex. Role: suggested varying the negative set for the shirt ROC.
    Modifications: I wrote and tested the function.
    """
    shirt = labels == 6
    upper = np.isin(labels, upper_body)
    areas = []
    for subset in (np.ones_like(shirt), upper, shirt | ~upper):
        fpr, tpr, _ = roc_curve(shirt[subset], probabilities[subset, 6])
        areas.append(float(auc(fpr, tpr)))
    return areas
