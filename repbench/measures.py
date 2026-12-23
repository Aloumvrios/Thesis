"""Data-complexity measures ("meta-features") of a labelled dataset.

Computed per task x representation, without training the classifiers being predicted.

Literature measures (Ho & Basu 2002; Lorena et al. 2019, names as in ECoL):
  f1   1/(1+max Fisher discriminant ratio)        -- low = some feature separates classes
  f3   1 - max individual feature efficiency, averaged over class pairs
  n1   fraction of points on class-crossing MST edges
  n2   intra/extra nearest-neighbour distance ratio, as r/(1+r)
  n3   leave-one-out 1-NN error
  l2   training error of a linear classifier
  t2   features / samples;  t4  PCA components for 95% variance / features
  id   intrinsic dimension (TwoNN; replaces the thesis' order-dependent fractal dimension)

Thesis measures (fixed):
  overl_mean, overl_std, overl_q3  per-instance share of class bounding boxes containing it
                                   (the thesis accidentally included the label as a dimension)
  feat_eff                         share of instances inside exactly one class box
  sd, skew, kurt, corr_mean, corr_std   statistical descriptors of the features

Distance-based measures use standardized features with constant columns removed. All
measures are invariant to label names, row order and column order (tested).
"""
from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

MAX_CORR_FEATURES = 400


def _prepare(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop constant columns; return (X, standardized Z, column variances).

    X keeps its input precision (encoders give float32): the measures that use X only
    compare values, so upcasting would only cost memory. Z and all sums are float64.
    """
    X = np.asarray(X)
    if X.dtype not in (np.float32, np.float64):
        X = X.astype(np.float64)
    var = X.var(axis=0, dtype=np.float64)
    keep = var > 0
    if not keep.any():
        X, var = np.zeros((len(X), 1)), np.zeros(1)
        return X, X.copy(), var
    X, var = X[:, keep], var[keep]
    Z = X.astype(np.float64)  # the only float64 copy; standardized in place
    Z -= X.mean(axis=0, dtype=np.float64)
    Z /= np.sqrt(var)
    return X, Z, var


def fisher_f1(Z, y, classes):
    mu = Z.mean(0)
    num = sum((y == c).sum() * (Z[y == c].mean(0) - mu) ** 2 for c in classes)
    den = sum(((Z[y == c] - Z[y == c].mean(0)) ** 2).sum(0) for c in classes)
    ratio = np.where(den > 0, num / np.where(den > 0, den, 1), np.where(num > 0, np.inf, 0))
    return float(1 / (1 + ratio.max()))


def feature_efficiency_f3(X, y, classes):
    vals = []
    for a, b in combinations(classes, 2):
        A, B = X[y == a], X[y == b]
        lo = np.maximum(A.min(0), B.min(0))
        hi = np.minimum(A.max(0), B.max(0))
        inside = (((A >= lo) & (A <= hi)).sum(0) + ((B >= lo) & (B <= hi)).sum(0)) \
            / (len(A) + len(B))
        vals.append(1 - (1 - inside).max())
    return float(np.mean(vals))


def box_overlap(X, y, classes):
    """Thesis overlap statistics on per-class bounding boxes (features only)."""
    member = np.zeros((len(X), len(classes)), dtype=bool)
    for j, c in enumerate(classes):
        Xc = X[y == c]
        member[:, j] = ((X >= Xc.min(0)) & (X <= Xc.max(0))).all(axis=1)
    ratio = member.sum(1) / len(classes)
    return dict(overl_mean=ratio.mean(), overl_std=ratio.std(),
                overl_q3=np.quantile(ratio, 0.75), feat_eff=(member.sum(1) == 1).mean())


def neighbourhood(D, y):
    n = len(y)
    mst = minimum_spanning_tree(D).tocoo()
    cross = y[mst.row] != y[mst.col]
    border = np.zeros(n, dtype=bool)
    border[mst.row[cross]] = border[mst.col[cross]] = True
    Dn = D + np.diag(np.full(n, np.inf))
    same = y[:, None] == y[None, :]
    intra = np.where(same, Dn, np.inf).min(1)
    extra = np.where(~same, Dn, np.inf).min(1)
    r = intra.sum() / extra.sum()
    nn = Dn.argmin(1)
    return dict(n1=border.mean(), n2=r / (1 + r), n3=(y[nn] != y).mean())


def twonn_id(D):
    Dn = np.sort(D + np.diag(np.full(len(D), np.inf)), axis=1)
    r1, r2 = Dn[:, 0], Dn[:, 1]
    ok = r1 > 0
    mu = r2[ok] / r1[ok]
    mu = mu[np.isfinite(mu) & (mu > 1)]
    return float(len(mu) / np.log(mu).sum()) if len(mu) else np.nan


def linear_l2(Z, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = LogisticRegression(C=1.0, max_iter=2000).fit(Z, y)
    return float(1 - balanced_accuracy_score(y, m.predict(Z)))


def statistical(X, Z, var, block: int = 2048):
    """Feature-wise sd, skewness, kurtosis (as scipy, biased) and absolute correlations.

    Skewness and kurtosis are the 3rd and 4th moments of the standardized columns,
    computed in column blocks so no extra full-size array is made.
    """
    n = len(X)
    m3, m4 = np.empty(Z.shape[1]), np.empty(Z.shape[1])
    for b in range(0, Z.shape[1], block):
        z2 = Z[:, b:b + block] ** 2
        m3[b:b + block] = (z2 * Z[:, b:b + block]).mean(0)
        m4[b:b + block] = (z2 * z2).mean(0)
    if X.shape[1] > MAX_CORR_FEATURES:  # most variable columns: order-invariant choice
        order = np.lexsort((np.arange(X.shape[1]), -var))
        Xs = X[:, np.sort(order[:MAX_CORR_FEATURES])]
    else:
        Xs = X
    out = dict(sd=float(np.sqrt((var * n / (n - 1)).mean())),
               skew=float(np.nanmean(m3)), kurt=float(np.nanmean(m4 - 3)))
    if Xs.shape[1] > 1:
        C = np.corrcoef(Xs, rowvar=False)
        v = np.abs(C[np.triu_indices_from(C, 1)])
        out.update(corr_mean=float(np.nanmean(v)), corr_std=float(np.nanstd(v)))
    else:
        out.update(corr_mean=np.nan, corr_std=np.nan)
    return out


def _gram_views(Z):
    """Distances, PCA spectrum and full-rank PC scores via the n x n Gram matrix.

    Exact equivalents of pdist(Z), PCA().fit(Z) and Z itself (up to rotation), but fast
    when there are far more features than samples (padded positional encodings).
    """
    G = Z @ Z.T  # Z is already centred
    sq = np.diag(G)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * G, 0))
    np.fill_diagonal(D, 0)
    w, U = np.linalg.eigh(G)
    w, U = w[::-1], U[:, ::-1]
    keep = w > w[0] * 1e-10
    scores = U[:, keep] * np.sqrt(w[keep])  # same geometry as Z, rank(Z) columns
    explained = w[keep] / w[keep].sum()
    return D, explained, scores


def compute_measures(X: np.ndarray, y) -> dict[str, float]:
    y = np.asarray(y)
    classes = np.unique(y)
    X, Z, var = _prepare(X)
    if Z.shape[1] > len(y):
        D, explained, Zr = _gram_views(Z)
    else:
        D = squareform(pdist(Z))
        explained = PCA().fit(Z).explained_variance_ratio_
        Zr = Z
    m = dict(f1=fisher_f1(Z, y, classes), f3=feature_efficiency_f3(X, y, classes),
             l2=linear_l2(Zr, y),  # L2-penalised LR is rotation invariant: Zr == Z here
             t2=X.shape[1] / len(y),
             t4=int(np.searchsorted(np.cumsum(explained), 0.95) + 1) / X.shape[1],
             id=twonn_id(D))
    m.update(neighbourhood(D, y))
    m.update(box_overlap(X, y, classes))
    m.update(statistical(X, Z, var))
    return {k: float(v) for k, v in m.items()}


def measure_task(task, seqs: pd.DataFrame, reprs: list[str]) -> pd.DataFrame:
    from .representations import encode, family
    s = seqs.seq.values[task.rows].tolist()
    y = seqs.label.values[task.rows]
    rows = []
    for rep in reprs:
        rows.append(dict(task_id=task.task_id, k=task.k, representation=rep,
                         family=family(rep), **compute_measures(encode(rep, s), y)))
    return pd.DataFrame(rows)
