# CellGemma × ALZ lane

PR 45 records a zero-shot benchmark and a retrospective screen of measured
perturbations. It establishes neither a ranking of unseen knockouts by
Alzheimer's signature reversal nor a treatment effect.

| Dataset | Scored targets | Leave-one-target-out mean shift | Zero-shot CellGemma |
| --- | ---: | ---: | ---: |
| NeuroKO iAstrocytes | 11 | 0.607 | 0.358 |
| GSE289721 iPSC microglia | 6 | 0.424 | 0.262 |

Values are mean Pearson correlations between predicted and measured
pseudobulk expression changes across genes. CellGemma missed the preset
improvement of 0.05 on both datasets. The assay-trained microglia decoder
reached 0.701 when supplied the true residual gene list for the test
target. That value describes an oracle ceiling. The six-target
extrapolator probe produced nearly identical reversal scores across
targets and supplied no validated ranking. [Per-target benchmark](run/scores.json)

## What the measured screen supports

Each score is the cosine between an observed target-minus-control shift
and the negative AD signature, on the 2,000 shared genes with the largest
absolute signature values. Positive values indicate a shift pointing
toward control along that signature. They measure direction, not how far
a cell moved or whether its function improved. The table covers 192
astrocyte targets, 209 neuronal targets and six microglia targets. Some
targets occur in multiple cell types or signature comparisons. [Measured cosines](run/p2_screen.csv)

The original gene shuffle flagged **65 of 192 astrocyte knockouts (33.9%)**
against the SEA-AD astrocyte signature at a two-sided three-standard-deviation
cutoff. A standard normal null puts **0.27%** beyond that cutoff. The shuffle
breaks gene correlations. The 33.9% is the observed flag rate in measured
knockouts, not an estimate of the false-positive rate from known-null targets.
We withdraw the candidate z-values, permutation p-values and associated hit
calls. Resampling the disease donors tested sign stability while holding the
knockout measurements fixed. [Archived shuffle inputs for the audit](run/archive/p2_screen_gene_shuffle.csv)

P2-7 used the held knockout's own measured cells to construct its conditioning
vector for FOXF1 and APP. The generator fit excluded those cells, but sampling
still required them. The run is retained as an oracle reconstruction, and its
comparison to another knockout's vector supplies no evidence of unseen-target
prediction. [Oracle code](p2_embed_pgan.py) · [Archived output](run/archive/p2_embed_pgan_oracle.json)

## Handoff

Can a model rank previously unseen knockouts by their measured reversal of
the SEA-AD astrocyte signature? The first gate is whether that target ranking
repeats across NeuroKO astrocyte sequencing batches. If it fails the preset
repeatability rule, stop before fitting models. If it passes, hold out entire
knockouts across batches and guides. Freeze preprocessing and predictions
before using any held knockout cells to score the ranking. Compare the rank
correlation to the prespecified baselines and shuffled-target control within
the two-GPU-hour cap. The neuronal Stage A pilot stopped at its first gate.
PR 45 contains no astrocyte gate result. [Stage A record](../paper_watch/notes/neuroko_stage_a.md)

The subsequent [astrocyte test](astrocyte-holdout/README.md) stopped at 0.277 across 123 development knockouts, below its 0.30 repeatability threshold. The 61 reserved responses stayed sealed. The [functional follow-up](astrocyte-holdout/outcomes/README.md) compared RNA, oxidation and protein-folding stress in published measurements. The [program status](../STATUS.md#treatment-research) records how those findings affect drug selection.

## Reproduction and provenance

- Run `python -m pytest tests/test_cellgemma_record.py` from the repo root
  to verify the descriptive table, three-sigma count, oracle input and
  zero-shot summary against the committed record.
- With the source H5ADs and GSE feature map, regenerate the measured table
  with `python cellgemma-alz/p2c_screen.py --data-dir /path/to/data`.
  The donor signatures are in `run/`. The full matrices, derived bulk
  caches and model weights are external.
- The original lane used about 0.98 GPU-hours. The ledger records its
  prompts, model settings, phase-by-phase decisions and limitations.
  [Experiment ledger](LEDGER.md)
