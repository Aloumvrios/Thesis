"""Generate a benchmark of genuinely different classification tasks.

The thesis drew 30 random subsets of one class pool per setting; they turned out to be
near-copies of each other, so classifier scores barely varied and there was nothing for
meta-features to explain. Here every task is a different choice of classes (2 to 5 of the
18 available), with a balanced, fixed number of sequences per class. That gives real
variation in difficulty (e.g. human vs worm UCNEs is easy, exons vs their surrogates is
hard) and a known chance level.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Task:
    task_id: str
    classes: list[str]
    n_per_class: int
    seed: int
    rows: list[int]  # row indices into the sequence table

    @property
    def k(self) -> int:
        return len(self.classes)


def make_tasks(seqs: pd.DataFrame, n_tasks: dict[int, int], n_per_class: int = 300,
               seed: int = 2020) -> list[Task]:
    """n_tasks maps number of classes -> number of distinct class sets to draw."""
    counts = seqs.label.value_counts()
    pool = sorted(counts[counts >= n_per_class].index)
    rng = random.Random(seed)
    by_label = {lab: np.flatnonzero(seqs.label.values == lab) for lab in pool}
    tasks: list[Task] = []
    for k, n in sorted(n_tasks.items()):
        combos = list(combinations(pool, k))
        if n > len(combos):
            raise ValueError(f"only {len(combos)} class sets of size {k}")
        for j, classes in enumerate(rng.sample(combos, n)):
            tseed = rng.randrange(2**31)
            r = np.random.default_rng(tseed)
            rows = np.concatenate([r.choice(by_label[c], n_per_class, replace=False)
                                   for c in classes])
            tasks.append(Task(f"k{k}_{j:03d}", list(classes), n_per_class, tseed,
                              sorted(int(i) for i in rows)))
    return tasks


def save_tasks(tasks: list[Task], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for t in tasks:
            f.write(json.dumps(asdict(t)) + "\n")


def load_tasks(path: str | Path) -> list[Task]:
    with open(path) as f:
        return [Task(**json.loads(line)) for line in f if line.strip()]
