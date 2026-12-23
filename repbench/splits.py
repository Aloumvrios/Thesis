"""Leakage-safe cross-validation.

Exact duplicates are already removed when the sequence table is built. Near-duplicates
(homologous or overlapping sequences, e.g. the same element extracted with different
boundaries) are handled here: sequences sharing a long k-mer, in either orientation, are
put in the same group, and groups never straddle a train/test boundary.

Low-complexity k-mers (e.g. poly-A runs) and k-mers shared by many sequences are ignored,
because they chain unrelated sequences into one giant group.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

_COMP = str.maketrans("ACGT", "TGCA")


def _canonical(kmer: str) -> str:
    rc = kmer.translate(_COMP)[::-1]
    return min(kmer, rc)


def _entropy(kmer: str) -> float:
    n = len(kmer)
    return -sum(c / n * math.log2(c / n) for c in Counter(kmer).values())


def homology_groups(seqs: list[str], k: int = 20, max_share: int = 10,
                    min_entropy: float = 1.5) -> np.ndarray:
    """Group ids such that sequences sharing an informative canonical k-mer share a group."""
    owners: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(seqs):
        seen = set()
        for j in range(len(s) - k + 1):
            km = _canonical(s[j:j + k])
            if km not in seen:
                seen.add(km)
                owners[km].append(i)

    parent = list(range(len(seqs)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for km, idx in owners.items():
        if len(idx) < 2 or len(idx) > max_share or _entropy(km) < min_entropy:
            continue
        root = find(idx[0])
        for i in idx[1:]:
            r = find(i)
            if r != root:
                parent[r] = root
    roots = [find(i) for i in range(len(seqs))]
    _, gid = np.unique(roots, return_inverse=True)
    return gid


def cv_splits(y, groups, n_splits: int = 5, n_repeats: int = 2, seed: int = 0):
    """Yield (repeat, fold, train_idx, test_idx) for repeated stratified group k-fold."""
    y = np.asarray(y)
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for f, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
            yield r, f, tr, te
