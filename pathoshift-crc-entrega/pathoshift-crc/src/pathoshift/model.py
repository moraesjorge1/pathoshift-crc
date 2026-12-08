"""StandardScaler + Regressão Logística multinomial; C escolhido na validação limpa (spec D5)."""
from __future__ import annotations

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build(C: float, seed: int):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, random_state=seed))


def fit_select(Xtr, ytr, Xva, yva, C_grid, seed):
    scores, best = {}, None
    for C in C_grid:
        m = build(C, seed).fit(Xtr, ytr)
        scores[C] = float(f1_score(yva, m.predict(Xva), average="macro"))
        if best is None or scores[C] > scores[best[0]]:
            best = (C, m)
    return best[1], best[0], scores


def predict(model, X):
    proba = model.predict_proba(X)
    idx = proba.argmax(1)
    return model.classes_[idx], proba[np.arange(len(idx)), idx]


save = joblib.dump
load = joblib.load
