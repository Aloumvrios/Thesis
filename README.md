# Thesis
Biological data representations and the estimation of usefulness for analysis tasks (working title)

MSc thesis, University of the Peloponnese & NCSR "Demokritos", 2021. This repository now
holds a clean rebuild (`repbench/`) next to the original code (the top-level
`thesis_core`, `repr_core`, `ml_core`, `similarity_inv` packages, kept for reference).
Why the rebuild was needed: [docs/AUDIT.md](docs/AUDIT.md).

## The question
Can we tell, without training classifiers, how well a DNA sequence representation will
support a classification task? The rebuild answers it with:

1. **Data**: the raw sequences behind the thesis ARFF files, recovered exactly,
   deduplicated, with conflicting labels dropped (33,220 sequences, 18 classes).
2. **Tasks**: many genuinely different tasks (2 to 5 classes drawn from the 18), balanced,
   so difficulty really varies and chance level is known.
3. **Representations**: the thesis' positional encodings, recomputed from the sequences,
   plus k-mer spectra, FCGS signal features and a length-only baseline.
4. **Ground truth**: balanced accuracy over a fixed model panel (logistic regression,
   random forest, kNN), repeated stratified *group* k-fold CV. Near-duplicate sequences
   (shared 20-mers, either strand) never straddle train and test.
5. **Measures**: standard data-complexity measures plus the thesis' overlap measures with
   their bugs fixed.
6. **Analysis**: leave-task-out prediction of performance from the measures, and whether
   they pick the best representation for an unseen task.

## Setup
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
```

### Where data and results go
Nothing derived goes into git (the repository is public). The work folder is chosen by,
in order: the `THESIS_WORK` environment variable, the path in a git-ignored file
`.thesis_work` at the repo root (currently `E:\ThesisWork`), or `work/` in the repo.

Raw inputs are read from `THESIS_DATA` if set, else `<work folder>\raw` if present (a local
mirror of the inputs), else the original Google Drive thesis folder. All use the layout
`data2\<Representation>\*.arff` and `data\UCNEs\**\*.fas`. Only the AtomicNumber and
IntegerNumber ARFF folders and the UCNE FASTA files are needed.

## Running
```powershell
.venv\Scripts\python -m repbench build-data   # -> sequences.csv.gz
.venv\Scripts\python -m repbench make-tasks   # -> results\exp1\tasks.jsonl
.venv\Scripts\python -m repbench evaluate     # -> results\exp1\scores\  (resumable)
.venv\Scripts\python -m repbench measures     # -> results\exp1\measures\ (resumable)
.venv\Scripts\python -m repbench analyze      # -> results\exp1\report.md
```
Use `--exp NAME` for a new experiment, `--reprs ...` to choose representations,
`--jobs N` for parallel workers and `--limit N` for a quick trial on the first N tasks.

## Layout
| Module | Purpose |
|---|---|
| `repbench/dataset.py` | sparse ARFF reader, sequence recovery, deduplication |
| `repbench/tasks.py` | task benchmark generation |
| `repbench/splits.py` | homology groups and repeated stratified group k-fold |
| `repbench/representations.py` | encoders (positional, k-mer, FCGS, length) |
| `repbench/evaluate.py` | model panel and cross-validated scores |
| `repbench/measures.py` | complexity measures |
| `repbench/analyze.py` | statistics and report |

## Status
- [x] Rebuild of data, tasks, splits, representations, evaluation, measures, analysis
- [x] First experiment (`exp1`: 48 tasks x 11 representations)
- [ ] DNA language-model embeddings as representations (option A of the plan)
- [ ] Training-free usefulness estimators beyond complexity measures (e.g. LogME, kNN probes)
- [ ] External datasets (e.g. genomic benchmark suites) to test generalization
