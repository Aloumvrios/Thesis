# Audit of the 2021 pipeline (December 2026)

What was checked, how, and what it means for the thesis results. Scripts and the copies
of the original results used here are kept outside git (see the README for the work folder).

## Where the code is
The code that produced the thesis results is the version in the Google Drive `thesis`
folder (February 2021), not the older version in this repository's legacy packages.

## Findings

| # | Problem | How it was checked | Effect |
|---|---|---|---|
| 1 | The "Mantel test" subset filter is a permutation test on the *means* of pooled pairwise distances. Distances are not independent, so it rejects almost always. | Pairs of subsets drawn from the same distribution: rejected 72% (n=100), 90% (n=1000) in simulation, 96% on real IntegerNumber data. | The 30 subsets are ordinary random draws from one pool; they are not "adequately different". It is also not a Mantel test. |
| 2 | Almost no variation to explain. | Score SD across subsets 0.01-0.03; about half of it is the noise of a single 70/30 split. | The target of the regression is mostly noise. |
| 3 | Results are at chance level overall. | Re-analysis of the saved result files: 35/351 Spearman tests significant vs ~18 expected (permutation p=0.02); 8 survive FDR. Leave-one-out R2 > 0 in 1 of 28 meta-datasets. | The claim that meta-features predict performance is not supported. |
| 4 | "Modified" OLS models were selected by searching feature combinations on the same 30 points, then tested on them. | Methodology review. | Their p-values are invalid. Table 4.4 (t = 35.4 with overall F = 2.72) is internally inconsistent. |
| 5 | Label names differ between representations (AtomicNumber reuses "Human", "Exons" for different classes). | 7,487 AtomicNumber sequences carry conflicting labels; with IntegerNumber names only 7 do (rows are aligned). | The "same" k-class task means different classes in different representations. |
| 6 | Duplicates were not removed (the thesis says they were). | 47,660 rows, 33,532 unique sequences. | Duplicated rows can fall in both train and test. |
| 7 | Overlap hypervolume included the class label as a dimension. | Changing the label coding changed its value. | Measure invalid. |
| 8 | Fractal dimension depended on row and column order. | Reordering columns of the same data: 1.0, 0.81, 1.31. | Measure meaningless for tabular data. |
| 9 | FCGSR features: `Smean` is identically ~0, `prms` depends only on the first value, rms/variance duplicate std/mean. | Direct test. | Fewer real features than reported. |
| 10 | Positional encodings are zero-padded and unaligned, so a feature is "the base at position i". | On deduplicated, balanced tasks, sequence length alone nearly matches them (0.48 vs 0.52 balanced accuracy on human/insect/worm UCNEs); k-mer frequencies reach 0.80. | Difficulty is driven by encoding and padding, not by dataset traits. |
| 11 | Classifier names misaligned (9 names, 10 models: the label "QDA" holds Naive Bayes, QDA never runs). Fitted models were cached per representation, not per subset. | Code review; the cache files' timestamps match the score files. | Column labels wrong; the mean score is unaffected. Reuse of cached models could not be reproduced exactly, so its effect is unconfirmed. |
| 12 | FASTA parsing dropped the last base of every sequence (`line[:-2]` on files with LF line endings). | Byte inspection. | Minor. |

Correction: an earlier draft of this audit said rows with a missing class (`?`) were merged
into class 0. That was wrong: the `?` values are missing *feature* values at the last
position; no class labels are missing.

## What carries over
The research question, the representation families, the raw sequences (recovered exactly
from the ARFF files: all 4,336 UCNE FASTA sequences match, labels agree) and the idea of
overlap-based measures. The rebuild in `repbench/` fixes the problems above.
