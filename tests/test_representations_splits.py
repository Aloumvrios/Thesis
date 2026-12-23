import numpy as np
import pytest

from repbench.representations import REGISTRY, encode, kmer_spectrum, to_codes
from repbench.splits import cv_splits, homology_groups

SEQS = ["ACGTACGTAC", "TTTTGGGGCCAA", "GATTACA" * 3]


@pytest.mark.parametrize("name", sorted(n for n, (fam, _) in REGISTRY.items()
                                         if fam != "language model"))  # tested below
def test_every_encoder_returns_finite_matrix(name):
    X = encode(name, SEQS)
    assert X.shape[0] == len(SEQS) and X.dtype == np.float32
    assert np.isfinite(X).all()


def test_positional_padding_and_values():
    X = encode("integer", ["ACG", "T"])
    assert X.tolist() == [[2, 1, 3], [0, 0, 0]]  # T encodes 0, like the padding (as in the thesis)
    Z = encode("zcurve", ["AA"])
    assert Z.tolist() == [[1, 1, 1, 2, 2, 2]]


def test_kmer_spectrum_counts():
    spec = kmer_spectrum(["AAC"], 2)[0]
    assert spec[0] == 0.5 and spec[1] == 0.5 and spec.sum() == pytest.approx(1)


def test_rejects_non_acgt():
    with pytest.raises(ValueError):
        to_codes("ACGN")


def test_homology_groups_link_overlaps_and_reverse_complements():
    core = "ACGTTGCAAGCTAGGCTTACGATCG"          # 25 informative bases
    rc = core.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    seqs = ["TT" + core, rc + "GG", "A" * 40, "A" * 39 + "C",
            "CATGCATGGTACCAGTTGACCTGAAGT"]
    g = homology_groups(seqs)
    assert g[0] == g[1]                         # overlap, reverse complement
    assert g[2] != g[3]                         # poly-A is low complexity: no link
    assert len({g[0], g[2], g[3], g[4]}) == 4


def test_cv_splits_keep_groups_together():
    y = np.repeat([0, 1], 50)
    groups = np.arange(100) // 4
    for _, _, tr, te in cv_splits(y, groups, n_splits=5, n_repeats=2):
        assert not set(groups[tr]) & set(groups[te])


def test_language_model_lookup_and_pooling(tmp_path, monkeypatch):
    import pandas as pd
    import torch
    from repbench import config, embeddings
    seqs = ["ACGTACGT", "GGGCCCAA", "TTTTACGA"]
    pd.DataFrame({"seq": seqs, "label": ["a", "b", "a"]}).to_csv(tmp_path / "s.csv.gz", index=False)
    (tmp_path / "embeddings").mkdir()
    X = np.arange(6, dtype=np.float32).reshape(3, 2)
    np.savez(tmp_path / "embeddings" / "nt500.npz", X=X, fingerprint=embeddings._fingerprint(seqs))
    monkeypatch.setattr(config, "SEQUENCES", tmp_path / "s.csv.gz")
    monkeypatch.setattr(config, "WORK", tmp_path)
    monkeypatch.setattr(embeddings, "_CACHE", {})
    from repbench.representations import encode, family
    assert family("nt500") == "language model"
    assert np.array_equal(encode("nt500", ["TTTTACGA", "ACGTACGT"]), X[[2, 0]])
    h = torch.tensor([[[1., 1.], [3., 5.], [9., 9.]]])
    assert torch.allclose(embeddings.masked_mean(h, torch.tensor([[0, 1, 1]])), torch.tensor([[6., 7.]]))


def test_lookup_refuses_embeddings_of_other_sequences(tmp_path, monkeypatch):
    import pandas as pd
    from repbench import config, embeddings
    pd.DataFrame({"seq": ["ACGT"], "label": ["a"]}).to_csv(tmp_path / "s.csv.gz", index=False)
    (tmp_path / "embeddings").mkdir()
    np.savez(tmp_path / "embeddings" / "nt500.npz", X=np.zeros((1, 2)), fingerprint="other")
    monkeypatch.setattr(config, "SEQUENCES", tmp_path / "s.csv.gz")
    monkeypatch.setattr(config, "WORK", tmp_path)
    monkeypatch.setattr(embeddings, "_CACHE", {})
    with pytest.raises(ValueError):
        embeddings.lookup("nt500", ["ACGT"])
