"""Sequence representations, all computed directly from the nucleotide strings.

Families
* positional: one value (or 3D point) per base, zero-padded to the longest sequence in the
  task. These are the encodings the thesis received as ARFF files.
* composition: k-mer frequency spectra, which ignore position.
* signal: the FCGS signal features the thesis implemented (broken ones removed).
* baseline: sequence length alone, to expose length confounds.

Each encoder maps a list of sequences to a float32 matrix (n_sequences, n_features).
DNA language-model embeddings will plug into the same registry later.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import scipy.signal

CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
_LUT = np.full(256, -1, dtype=np.int8)
for _b, _i in CODE.items():
    _LUT[ord(_b)] = _i


def to_codes(seq: str) -> np.ndarray:
    c = _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    if (c < 0).any():
        raise ValueError("sequence contains characters other than ACGT")
    return c


# ---- positional encodings (per-base values in A, C, G, T order) -------------------------
_S2, _S6 = np.sqrt(2), np.sqrt(6)
PER_BASE = {
    "integer": [[2], [1], [3], [0]],                     # T=0, C=1, A=2, G=3
    "real": [[-1.5], [0.5], [-0.5], [1.5]],
    "atomic": [[70], [58], [78], [66]],                  # literature value T=66 (thesis data used 60)
    "eiip": [[0.1260], [0.1340], [0.0806], [0.1335]],
    "paired": [[1], [-1], [-1], [1]],                    # A/T = 1, C/G = -1
    "tetrahedron": [[0, 0, 1], [-_S2 / 3, _S6 / 3, -1 / 3],
                    [-_S2 / 3, -_S6 / 3, -1 / 3], [2 * _S2 / 3, 0, -1 / 3]],
}
# cumulative walks: per-base steps, summed along the sequence
WALK_STEP = {
    "dnawalk": [[1], [-1], [1], [-1]],                   # purine +1, pyrimidine -1
    "zcurve": [[1, 1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]],
}


def _positional(seqs: list[str], table, cumulative: bool) -> np.ndarray:
    table = np.asarray(table, dtype=np.float32)
    d = table.shape[1]
    width = max(len(s) for s in seqs)
    out = np.zeros((len(seqs), width, d), dtype=np.float32)
    for i, s in enumerate(seqs):
        v = table[to_codes(s)]
        out[i, :len(s)] = np.cumsum(v, axis=0) if cumulative else v
    # position-major layout: [pos0_dim0, pos0_dim1, ..., pos1_dim0, ...]
    return out.reshape(len(seqs), width * d)


# ---- composition -------------------------------------------------------------------------
def kmer_spectrum(seqs: list[str], k: int) -> np.ndarray:
    out = np.zeros((len(seqs), 4 ** k), dtype=np.float32)
    w = 4 ** np.arange(k - 1, -1, -1)
    for i, s in enumerate(seqs):
        c = to_codes(s).astype(np.int64)
        if len(c) < k:
            continue
        idx = np.lib.stride_tricks.sliding_window_view(c, k) @ w
        out[i] = np.bincount(idx, minlength=4 ** k) / len(idx)
    return out


# ---- FCGS signal features (thesis, chapter 2.2.9) ----------------------------------------
def fcgs_features(seqs: list[str], k: int = 2) -> np.ndarray:
    """Signal = frequency of the k-mer starting at each position (within that sequence).

    Kept: mean, median, std, energy per base, max-peak density, mean PSD.
    Dropped from the thesis version: variance and rms (redundant with std/mean),
    Smean (identically zero) and prms (depended only on the first value).
    """
    spec = kmer_spectrum(seqs, k)
    w = 4 ** np.arange(k - 1, -1, -1)
    rows = []
    for i, s in enumerate(seqs):
        idx = np.lib.stride_tricks.sliding_window_view(to_codes(s).astype(np.int64), k) @ w
        sig = spec[i, idx].astype(np.float64)
        peaks, _ = scipy.signal.find_peaks(sig)
        _, psd = scipy.signal.welch(sig, nperseg=min(256, len(sig)))
        rows.append([sig.mean(), np.median(sig), sig.std(), np.mean(sig ** 2),
                     len(peaks) / len(sig), psd.mean()])
    return np.asarray(rows, dtype=np.float32)


def length_only(seqs: list[str]) -> np.ndarray:
    return np.array([[len(s)] for s in seqs], dtype=np.float32)


# ---- registry ----------------------------------------------------------------------------
Encoder = Callable[[list[str]], np.ndarray]
REGISTRY: dict[str, tuple[str, Encoder]] = {"length": ("baseline", length_only)}
for _name, _table in PER_BASE.items():
    REGISTRY[_name] = ("positional", lambda s, t=_table: _positional(s, t, cumulative=False))
for _name, _table in WALK_STEP.items():
    REGISTRY[_name] = ("positional", lambda s, t=_table: _positional(s, t, cumulative=True))
for _k in (2, 3, 4, 5, 6):
    REGISTRY[f"kmer{_k}"] = ("composition", lambda s, k=_k: kmer_spectrum(s, k))
REGISTRY["fcgs"] = ("signal", fcgs_features)


def _language_model(name: str) -> Encoder:
    def enc(seqs):
        from .embeddings import lookup
        return lookup(name, seqs)
    return enc


from .embeddings import MODELS as _LM  # noqa: E402  (no torch import at this point)
for _name in _LM:
    REGISTRY[_name] = ("language model", _language_model(_name))


def encode(name: str, seqs: list[str]) -> np.ndarray:
    return REGISTRY[name][1](seqs)


def family(name: str) -> str:
    return REGISTRY[name][0]
