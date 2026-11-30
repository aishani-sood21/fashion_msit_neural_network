"""Evaluation metrics in plain NumPy: confusion matrix, per-class accuracy, confused pairs."""

import numpy as np


def confusion_matrix(y_true, y_pred, num_classes=10):
    """cm[i, j] = number of samples whose true class is i and predicted class is j.

    Rows are true classes and columns are predictions, so the diagonal holds the
    correct predictions and everything off the diagonal is a mistake.
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)   # add 1 at (true, pred) for every sample
    return cm


def per_class_accuracy(cm):
    """Fraction of each true class predicted correctly (the recall of each class)."""
    return np.diag(cm) / cm.sum(axis=1)


def top_confused_pairs(cm, k=5):
    """The k class pairs {i, j} with the most mistakes in either direction.

    Returns a list of (i, j, i_as_j, j_as_i): true i predicted as j, and true j predicted as i.
    """
    pairs = []
    num_classes = cm.shape[0]
    for i in range(num_classes):
        for j in range(i + 1, num_classes):
            pairs.append((i, j, int(cm[i, j]), int(cm[j, i])))
    pairs.sort(key=lambda pair: pair[2] + pair[3], reverse=True)
    return pairs[:k]
