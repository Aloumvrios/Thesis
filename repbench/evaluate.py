"""Measure how well each representation supports each task.

Ground truth = balanced accuracy averaged over a fixed, diverse model panel and over
repeated stratified *group* k-fold CV (homology groups never straddle train/test).
Every model is fitted from scratch on every training fold.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .representations import encode, family
from .splits import cv_splits, homology_groups
from .tasks import Task

MODELS = {
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
    "rf": RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=0),
    "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=10)),
}


def task_data(task: Task, seqs: pd.DataFrame):
    s = seqs.seq.values[task.rows].tolist()
    y = seqs.label.values[task.rows]
    return s, y, homology_groups(s)


def evaluate_task(task: Task, seqs: pd.DataFrame, reprs: list[str],
                  models: dict = MODELS, n_splits: int = 5, n_repeats: int = 2) -> pd.DataFrame:
    s, y, groups = task_data(task, seqs)
    splits = list(cv_splits(y, groups, n_splits, n_repeats, seed=task.seed % 10_000))
    rows = []
    for rep in reprs:
        t0 = time.time()
        X = encode(rep, s)
        for mname, model in models.items():
            for r, f, tr, te in splits:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    m = clone(model).fit(X[tr], y[tr])
                rows.append(dict(task_id=task.task_id, k=task.k, representation=rep,
                                 family=family(rep), model=mname, repeat=r, fold=f,
                                 bal_acc=balanced_accuracy_score(y[te], m.predict(X[te]))))
        rows[-1]["seconds"] = time.time() - t0
    return pd.DataFrame(rows)
