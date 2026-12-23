"""Command line: python -m repbench <stage> [options]

Stages (each resumable; outputs go to the work folder, see repbench/config.py):
  build-data   recover sequences from the ARFF/FASTA inputs -> sequences.csv.gz
  embed        language-model embeddings of every sequence -> embeddings/<name>.npz
  make-tasks   draw the task benchmark                      -> results/<exp>/tasks.jsonl
  evaluate     cross-validated scores per task              -> results/<exp>/scores/*.csv
  measures     complexity measures per task/representation -> results/<exp>/measures/*.csv
  analyze      how well measures predict scores            -> results/<exp>/report.md
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # parallelism comes from running tasks side by side

import pandas as pd
from joblib import Parallel, delayed

from . import config

DEFAULT_REPRS = ["length", "integer", "real", "eiip", "tetrahedron", "dnawalk", "zcurve",
                 "kmer2", "kmer4", "kmer6", "fcgs", "nt500", "nt500_l12"]


def _exp_dir(name: str) -> Path:
    return config.RESULTS / name


def _per_task(stage: str, args, func):
    from .tasks import load_tasks
    exp = _exp_dir(args.exp)
    tasks = load_tasks(exp / "tasks.jsonl")
    if args.limit:
        tasks = tasks[:args.limit]
    out = exp / stage
    out.mkdir(parents=True, exist_ok=True)

    def missing(t):  # representations not yet in this task's file
        f = out / f"{t.task_id}.csv"
        have = set(pd.read_csv(f, usecols=["representation"]).representation) if f.exists() else set()
        return [r for r in args.reprs if r not in have]

    todo = [(t, m) for t in tasks if (m := missing(t))]
    print(f"{stage}: {len(tasks) - len(todo)} done, {len(todo)} to run, {args.jobs} jobs",
          flush=True)
    seqs = pd.read_csv(config.SEQUENCES)

    def run(t, reprs):
        t0 = time.time()
        df = func(t, seqs, reprs)
        f = out / f"{t.task_id}.csv"
        if f.exists():  # add the new representations to the existing results
            df = pd.concat([pd.read_csv(f), df], ignore_index=True)
        tmp = out / f"{t.task_id}.csv.tmp"
        df.to_csv(tmp, index=False)
        tmp.replace(out / f"{t.task_id}.csv")
        return f"{t.task_id} k={t.k} {', '.join(reprs)} {time.time() - t0:.0f}s"

    for msg in Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
            delayed(run)(t, m) for t, m in todo):
        print(msg, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog="repbench", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    sub.add_parser("build-data")
    em = sub.add_parser("embed")
    em.add_argument("--models", nargs="+", default=None, help="default: all known")
    mt = sub.add_parser("make-tasks")
    mt.add_argument("--exp", default="exp1")
    mt.add_argument("--n-per-class", type=int, default=300)
    mt.add_argument("--tasks", default="2:16,3:12,4:10,5:10",
                    help="classes:count pairs, e.g. 2:16,3:12")
    mt.add_argument("--seed", type=int, default=config.SEED)
    for name in ("evaluate", "measures"):
        sp = sub.add_parser(name)
        sp.add_argument("--exp", default="exp1")
        sp.add_argument("--reprs", nargs="+", default=DEFAULT_REPRS)
        sp.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
        sp.add_argument("--limit", type=int, default=0, help="only the first N tasks")
    an = sub.add_parser("analyze")
    an.add_argument("--exp", default="exp1")
    args = p.parse_args(argv)

    if args.stage == "build-data":
        from .dataset import build_sequences
        df = build_sequences(config.ATOMIC_DIR, config.INTEGER_DIR, config.FASTA_DIR)
        config.WORK.mkdir(parents=True, exist_ok=True)
        df.to_csv(config.SEQUENCES, index=False)
        print(f"wrote {config.SEQUENCES}")
    elif args.stage == "embed":
        from .embeddings import build_embeddings
        build_embeddings(pd.read_csv(config.SEQUENCES), config.WORK / "embeddings", args.models)
    elif args.stage == "make-tasks":
        from .tasks import make_tasks, save_tasks
        spec = {int(k): int(n) for k, n in (x.split(":") for x in args.tasks.split(","))}
        tasks = make_tasks(pd.read_csv(config.SEQUENCES), spec, args.n_per_class, args.seed)
        path = _exp_dir(args.exp) / "tasks.jsonl"
        if path.exists():
            sys.exit(f"{path} exists; delete it or use another --exp")
        save_tasks(tasks, path)
        print(f"wrote {len(tasks)} tasks to {path}")
    elif args.stage == "evaluate":
        from .evaluate import evaluate_task
        _per_task("scores", args, evaluate_task)
    elif args.stage == "measures":
        from .measures import measure_task
        _per_task("measures", args, measure_task)
    elif args.stage == "analyze":
        from .analyze import analyze
        analyze(_exp_dir(args.exp))


if __name__ == "__main__":
    main()
