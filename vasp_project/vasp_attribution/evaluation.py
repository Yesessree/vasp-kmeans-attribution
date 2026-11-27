"""Validation against confirmed VASP-linked wallets. Labels are used here ONLY."""
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, adjusted_rand_score,
                             normalized_mutual_info_score, confusion_matrix)


def purity(labels_true, clusters) -> float:
    ct = pd.crosstab(pd.Series(clusters, name="c"), pd.Series(labels_true, name="t"))
    return float(ct.max(axis=1).sum() / ct.values.sum())


def cluster_quality(labels_true, clusters) -> dict:
    return {"purity": purity(labels_true, clusters),
            "ARI": float(adjusted_rand_score(labels_true, clusters)),
            "NMI": float(normalized_mutual_info_score(labels_true, clusters))}


def attribution_scores(y_true, y_pred) -> dict:
    labels = sorted(set(y_true))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_precision": float(pm), "macro_recall": float(rm), "macro_f1": float(fm),
            "per_class": {l: {"precision": float(a), "recall": float(b), "f1": float(c)}
                          for l, a, b, c in zip(labels, p, r, f)},
            "labels": labels,
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()}
