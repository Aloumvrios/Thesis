"""Recover the raw DNA sequences behind the thesis ARFF files.

The ARFF files hold per-position encodings of sequences, zero-padded to a common width,
in *sparse* ARFF format (zeros and the first nominal class value are omitted).

* AtomicNumber has no zero codes (C=58, T=60, A=70, G=78), so it gives every base and the
  exact sequence length.
* IntegerNumber codes T as 0, which is indistinguishable from padding, but its class names
  are consistent across files (AtomicNumber reuses names such as "Human" for different
  classes in different files). Rows of the two folders are aligned file by file.

So: bases come from AtomicNumber, labels from IntegerNumber, and the IntegerNumber codes
are checked against the decoded bases.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ATOMIC_TO_BASE = {58.0: "C", 60.0: "T", 70.0: "A", 78.0: "G"}
INTEGER_CODE = {"T": 0.0, "C": 1.0, "A": 2.0, "G": 3.0}

_ATTR = re.compile(r"@attribute\s+('[^']*'|\"[^\"]*\"|\S+)\s+(.*)", re.I)


@dataclass
class ArffTable:
    name: str
    n_attributes: int
    class_values: list[str]
    # Each row: ({feature_index: value}, class_label). Missing values ('?') are dropped.
    rows: list[tuple[dict[int, float], str]]


def read_sparse_arff(path: str | Path) -> ArffTable:
    """Read a sparse (or dense) ARFF file whose last attribute is a nominal class."""
    path = Path(path)
    n_attr, class_values, rows, in_data = 0, [], [], False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            if not in_data:
                low = line.lower()
                if low.startswith("@attribute"):
                    n_attr += 1
                    m = _ATTR.match(line)
                    spec = m.group(2).strip() if m else ""
                    if spec.startswith("{"):
                        class_values = [v.strip().strip("'\"") for v in spec[1:-1].split(",")]
                elif low.startswith("@data"):
                    in_data = True
                continue
            rows.append(_parse_row(line, n_attr, class_values))
    if not class_values:
        raise ValueError(f"{path}: no nominal class attribute found")
    return ArffTable(path.name, n_attr, class_values, rows)


def _parse_row(line: str, n_attr: int, class_values: list[str]) -> tuple[dict[int, float], str]:
    cls_idx = n_attr - 1
    values: dict[int, float] = {}
    label = class_values[0]  # sparse ARFF omits the first nominal value
    if line.startswith("{"):
        items = (tok.strip().split(None, 1) for tok in line[1:-1].split(",") if tok.strip())
        pairs = ((int(i), v) for i, v in items)
    else:
        pairs = enumerate(tok.strip() for tok in line.split(","))
    for i, v in pairs:
        v = v.strip("'\"")
        if i == cls_idx:
            if v == "?":
                raise ValueError("missing class label")
            label = v
        elif v != "?":
            values[i] = float(v)
    return values, label


def decode_atomic(values: dict[int, float]) -> str:
    """Turn an AtomicNumber row into a nucleotide string (positions must be contiguous)."""
    n = max(values) + 1 if values else 0
    try:
        return "".join(ATOMIC_TO_BASE[values[i]] for i in range(n))
    except KeyError as e:
        raise ValueError(f"unexpected gap or code in AtomicNumber row: {e}") from None


def _suffix(name: str) -> str:
    m = re.search(r"(\d+[a-z]?)\.arff$", name, re.I)
    if not m:
        raise ValueError(f"cannot pair file {name}")
    return m.group(1)


def read_fasta(path: str | Path) -> list[str]:
    seqs, cur = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                cur = []
            elif line:
                cur.append(line.upper())
    if cur:
        seqs.append("".join(cur))
    return seqs


FASTA_LABEL = {"hUCNEs": "hUCNEs", "InsectUCNEs": "InsectUCNEs", "WormUCNEs": "WormUCNEs"}


def build_sequences(atomic_dir: str | Path, integer_dir: str | Path,
                    fasta_dir: str | Path | None = None, min_length: int = 30,
                    log=print) -> pd.DataFrame:
    """Return one row per unique sequence: seq, label, length, sources.

    Sequences that appear with more than one label are dropped (and reported).
    """
    atomic = {_suffix(p.name): p for p in Path(atomic_dir).glob("*.arff")}
    integer = {_suffix(p.name): p for p in Path(integer_dir).glob("*.arff")}
    if set(atomic) != set(integer):
        raise ValueError(f"unpaired files: {sorted(set(atomic) ^ set(integer))}")

    labels: dict[str, set[str]] = defaultdict(set)
    sources: dict[str, set[str]] = defaultdict(set)
    n_rows = n_bad = 0
    for key in sorted(atomic):
        a, b = read_sparse_arff(atomic[key]), read_sparse_arff(integer[key])
        if len(a.rows) != len(b.rows):
            raise ValueError(f"row count differs for pair {key}")
        for (av, _), (iv, label) in zip(a.rows, b.rows):
            n_rows += 1
            try:
                seq = decode_atomic(av)
            except ValueError:
                seq = ""
            if not seq:  # empty or malformed row
                n_bad += 1
                continue
            # cross-check every base against the IntegerNumber encoding
            if any(iv.get(i, 0.0) != INTEGER_CODE[c] for i, c in enumerate(seq)):
                raise ValueError(f"AtomicNumber and IntegerNumber disagree in pair {key}")
            labels[seq].add(label)
            sources[seq].add(f"arff:{key}")

    n_fasta = 0
    if fasta_dir is not None:
        for p in sorted(Path(fasta_dir).rglob("*.fas")):
            lab = FASTA_LABEL[p.stem]
            for s in read_fasta(p):
                n_fasta += 1
                labels[s].add(lab)
                sources[s].add(f"fasta:{p.parent.name}")

    conflicts = {s: l for s, l in labels.items() if len(l) > 1}
    keep = [s for s, l in labels.items()
            if len(l) == 1 and len(s) >= min_length and set(s) <= set("ACGT")]
    df = pd.DataFrame({
        "seq": keep,
        "label": [next(iter(labels[s])) for s in keep],
        "length": [len(s) for s in keep],
        "sources": [";".join(sorted(sources[s])) for s in keep],
    }).sort_values(["label", "seq"], ignore_index=True)
    log(f"ARFF rows {n_rows} (empty/malformed {n_bad}), FASTA records {n_fasta}, unique sequences "
        f"{len(labels)}, conflicting labels {len(conflicts)}, kept {len(df)} "
        f"(min length {min_length})")
    return df
