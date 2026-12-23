"""Paths and defaults.

Work folder (derived data, results): THESIS_WORK env var, else the path in the git-ignored
file .thesis_work at the repo root, else <repo>/work. Nothing derived goes into git: the
repo is public.

Raw inputs (ARFF + FASTA): THESIS_DATA env var, else <work>/raw if it exists (a local
mirror, much faster than Google Drive), else the original Google Drive thesis folder.
Both locations use the same layout: data2/<Representation>/*.arff and data/UCNEs/**/*.fas.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GOOGLE_DRIVE = Path("G:/My Drive/Study/DataScience/_Nikolaou_DSC18014_Thesis")


def _work_dir() -> Path:
    env = os.environ.get("THESIS_WORK")
    if env:
        return Path(env)
    pointer = REPO / ".thesis_work"
    if pointer.exists() and pointer.read_text().strip():
        return Path(pointer.read_text().strip())
    return REPO / "work"


def _data_root(work: Path) -> Path:
    env = os.environ.get("THESIS_DATA")
    if env:
        return Path(env)
    mirror = work / "raw"
    return mirror if (mirror / "data2").exists() else GOOGLE_DRIVE


WORK = _work_dir()
DATA_ROOT = _data_root(WORK)

ATOMIC_DIR = DATA_ROOT / "data2" / "AtomicNumber"
INTEGER_DIR = DATA_ROOT / "data2" / "IntegerNumber"
FASTA_DIR = DATA_ROOT / "data" / "UCNEs"

SEQUENCES = WORK / "sequences.csv.gz"
RESULTS = WORK / "results"

SEED = 2020
