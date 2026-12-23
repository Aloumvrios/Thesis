import numpy as np
import pytest

from repbench.measures import compute_measures


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (40, 6)), rng.normal(1.5, 1, (40, 6))])
    y = np.array(["a"] * 40 + ["b"] * 40)
    return X, y


def _same(m1, m2):
    for k in m1:
        assert m1[k] == pytest.approx(m2[k], rel=1e-6, abs=1e-9, nan_ok=True), k


def test_label_names_do_not_matter(data):
    X, y = data
    _same(compute_measures(X, y), compute_measures(X, np.where(y == "a", "zz", "b")))


def test_row_and_column_order_do_not_matter(data):
    X, y = data
    rng = np.random.default_rng(1)
    r, c = rng.permutation(len(X)), rng.permutation(X.shape[1])
    _same(compute_measures(X, y), compute_measures(X[r][:, c], y[r]))


def test_separable_data_scores_easier_than_noise():
    rng = np.random.default_rng(2)
    y = np.repeat([0, 1], 50)
    easy = np.c_[y * 10 + rng.normal(0, 0.1, 100), rng.normal(0, 1, (100, 3))]
    hard = rng.normal(0, 1, (100, 4))
    e, h = compute_measures(easy, y), compute_measures(hard, y)
    for k in ("f1", "f3", "n1", "n2", "n3", "l2"):
        assert e[k] < h[k], k


def test_constant_columns_and_single_feature_are_handled():
    y = np.repeat([0, 1], 10)
    X = np.c_[np.arange(20.0), np.ones(20)]
    m = compute_measures(X, y)
    assert m["t2"] == pytest.approx(1 / 20)
    assert np.isfinite(m["f1"]) and np.isfinite(m["n3"])


def test_wide_data_path_matches_direct_computation():
    """The Gram-matrix shortcut for wide data must give the same numbers."""
    from repbench import measures as M
    rng = np.random.default_rng(3)
    y = np.repeat(["a", "b", "c"], 12)
    X = rng.normal(0, 1, (36, 80)) + (np.arange(36)[:, None] // 12) * 0.3
    _, Z, _ = M._prepare(X)
    D, explained, Zr = M._gram_views(Z)
    from scipy.spatial.distance import pdist, squareform
    from sklearn.decomposition import PCA
    assert np.allclose(D, squareform(pdist(Z)), atol=1e-8)
    assert np.allclose(explained, PCA().fit(Z).explained_variance_ratio_[:len(explained)], atol=1e-8)
    assert M.linear_l2(Zr, y) == pytest.approx(M.linear_l2(Z, y), abs=1e-9)


def test_moments_match_scipy():
    from scipy.stats import kurtosis, skew
    from repbench import measures as M
    rng = np.random.default_rng(4)
    X = rng.gamma(2.0, 1.0, (60, 7)).astype(np.float32)
    X[:, 3] = 1.0  # constant column is dropped
    Xk, Z, var = M._prepare(X)
    out = M.statistical(Xk, Z, var)
    X64 = np.delete(X, 3, axis=1).astype(np.float64)
    assert out["skew"] == pytest.approx(np.mean(skew(X64, axis=0)), rel=1e-9)
    assert out["kurt"] == pytest.approx(np.mean(kurtosis(X64, axis=0)), rel=1e-9)
    assert out["sd"] == pytest.approx(np.sqrt(X64.var(0, ddof=1).mean()), rel=1e-9)
