import textwrap

import pytest

from repbench.dataset import build_sequences, decode_atomic, read_sparse_arff

HEADER = """@relation r
@attribute a0 numeric
@attribute a1 numeric
@attribute a2 numeric
@attribute Organism {{{classes}}}
@data
"""


def write(path, classes, rows):
    path.write_text(HEADER.format(classes=classes) + "\n".join(rows) + "\n")
    return path


def test_sparse_first_class_is_omitted(tmp_path):
    p = write(tmp_path / "Combined1.arff", "Human,Worm",
              ["{0 70,1 58}", "{0 78,2 60,3 Worm}"])
    t = read_sparse_arff(p)
    assert [lab for _, lab in t.rows] == ["Human", "Worm"]
    assert t.rows[1][0] == {0: 78.0, 2: 60.0}


def test_missing_feature_value_is_not_a_label(tmp_path):
    # a '?' on a feature must not be mistaken for a missing class
    p = write(tmp_path / "Combined2.arff", "A,B", ["{0 70,2 ?}", "{0 58,1 58,2 ?,3 B}"])
    t = read_sparse_arff(p)
    assert [lab for _, lab in t.rows] == ["A", "B"]
    assert 2 not in t.rows[0][0]


def test_dense_rows(tmp_path):
    p = write(tmp_path / "Combined3.arff", "A,B", ["70,58,0,B"])
    assert read_sparse_arff(p).rows == [({0: 70.0, 1: 58.0, 2: 0.0}, "B")]


def test_decode_atomic_rejects_gaps():
    assert decode_atomic({0: 70.0, 1: 58.0, 2: 78.0, 3: 60.0}) == "ACGT"
    with pytest.raises(ValueError):
        decode_atomic({0: 70.0, 2: 58.0})


def test_build_pairs_files_dedupes_and_drops_conflicts(tmp_path):
    a, i = tmp_path / "atomic", tmp_path / "integer"
    a.mkdir(), i.mkdir()
    # rows: ACG (X), ACG again (X, duplicate), TTA (X in file 1, Y in file 2 -> conflict)
    write(a / "Combined1.arff", "Q,R", ["{0 70,1 58,2 78}", "{0 70,1 58,2 78}", "{0 60,1 60,2 70}"])
    write(i / "Comparison1.arff", "X,Y", ["{0 2,1 1,2 3}", "{0 2,1 1,2 3}", "{2 2}"])
    write(a / "Combined2.arff", "Q,R", ["{0 60,1 60,2 70}"])
    write(i / "Comparison2.arff", "X,Y", ["{2 2,3 Y}"])
    df = build_sequences(a, i, min_length=1, log=lambda *_: None)
    assert df.to_dict("list")["seq"] == ["ACG"]
    assert df.label.tolist() == ["X"]


def test_build_detects_misaligned_encodings(tmp_path):
    a, i = tmp_path / "atomic", tmp_path / "integer"
    a.mkdir(), i.mkdir()
    write(a / "Combined1.arff", "Q,R", ["{0 70,1 58,2 78}"])
    write(i / "Comparison1.arff", "X,Y", ["{0 3,1 1,2 3}"])  # G instead of A at position 0
    with pytest.raises(ValueError, match="disagree"):
        build_sequences(a, i, min_length=1, log=lambda *_: None)
