"""Métricas locais (conferem com o avaliador oficial)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .data import CLASSES


def summarize(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=CLASSES, average="macro")),
        "by_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                     for i, c in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist(),
    }


def by_group(y_true, y_pred, groups) -> dict:
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    return {g: float(f1_score(y_true[groups == g], y_pred[groups == g], labels=CLASSES, average="macro"))
            for g in sorted(set(groups))}
