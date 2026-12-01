# SEA-AD readouts with donor-grouped inference

## Lipid–lysosome burden in held-out microglial donors

On the three splits, EMPF distance from control microglia had an inconsistent
association with donor lipid–lysosome burden. None reached the predeclared
correlation of 0.30. Every donor-bootstrap 95% interval for the model
correlation included zero. The Gaussian and centroid comparisons both
exceeded the model’s correlation in all three splits.

| Seed | Unique scored donors | Model Spearman ρ | Donor-grouped one-sided p | Gaussian ρ | Centroid ρ |
|---:|---:|---:|---:|---:|---:|
| 0 | 38 | −0.244 | 0.941 | −0.140 | −0.044 |
| 1 | 36 | 0.184 | 0.125 | 0.206 | 0.240 |
| 2 | 36 | 0.146 | 0.113 | 0.231 | 0.270 |

The split seed affects which control donors establish the reference, the
fit, the generated draws and the 25 cells selected per scored donor.
These results provide little support for using model distance as a proxy
for donor burden in this cohort. [Full results and input checksums](seaad_donor_inference_results.json)

## Cognition among donors with high pathology

The resilience readout scored 39 donor-by-region observations from 23
distinct donors. Each scored donor supplied 40 IT-neuron cells per region
for the distance comparisons. The table shows AUROC for dementia and the
one-sided cognition-label permutation p-value for EMPF.

| Seed | EMPF AUROC | Donor-grouped p | Gaussian AUROC | Centroid AUROC | Mitochondrial program AUROC |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.577 | 0.240 | 0.557 | 0.554 | 0.489 |
| 1 | 0.557 | 0.286 | 0.531 | 0.503 | 0.489 |
| 2 | 0.594 | 0.202 | 0.560 | 0.520 | 0.489 |

Every model AUROC fell below the specified 0.65. Each donor-bootstrap
95% interval included chance discrimination (0.50). At this cohort size
the data leave substantial uncertainty about the model’s discriminatory
ability.

## Vulnerability ordering across the two regions

Each row compares the deficit rankings across ten shared cell types.
The null permutes type labels in one region. The three seeds change the
sampled cells, fits and generated draws.

| Seed | EMPF Spearman ρ | Type-permutation p | Gaussian ρ | Raw composition ρ |
|---:|---:|---:|---:|---:|
| 0 | 0.758 | 0.0105 | 0.527 | -0.297 |
| 1 | 0.297 | 0.2079 | 0.673 | 0.055 |
| 2 | 0.818 | 0.0015 | 0.455 | -0.030 |

Seeds 0 and 2 showed cross-region concordance. Mean model correlation
was 0.624 versus 0.552 for the Gaussian comparator. Seed 1 fell below
the Gaussian and missed the predeclared permutation threshold. The
original iteration-9 model mean was 0.499. The simple comparators
reproduce the original rankings, while the refitted neural arms vary. The two
regional samples share donors and each representation was fitted on the
analysis cohort. The type-permutation test assesses label alignment within
these sampled regions. It provides no estimate of generalization to new donors.

## Cohort and reproduction

The AnG matrix contains 255,953 cells from 43 donors. The LEC matrix contains
182,260 cells from 34 of those same donors. The two regions contain 10,279
and 11,791 Immune-subclass cells, respectively. Donor-by-region rows from
overlapping donors are correlated observations.

To recreate the inputs, put the following six public release files under
`paper_watch/data/`. The published cell metadata also contains rows outside
the released expression matrices. The preparation script selects only barcodes
in each matrix and requires exactly one cell annotation and taxonomy record
for every measured cell.

- Expression data come from the 2026-06-30 matrix release. [AnG](https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/expression_matrices/SEA-AD-Multiregion-10X/20260630/AnG-10X-log2.h5ad), [LEC](https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/expression_matrices/SEA-AD-Multiregion-10X/20260630/LEC-10X-log2.h5ad).
- Cell-to-donor and disease annotations come from the 2026-08-01 metadata release. [Cell metadata](https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/SEA-AD-Multiregion-10X/20260801/cell_metadata.csv), [disease metadata](https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/SEA-AD-Multiregion-10X/20260801/disease.csv).
- Cell-to-supertype membership and parent subclass terms come from the 2026-07-11 taxonomy. [Membership](https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/SEA-AD-Multiregion-taxonomy/20260711/cell_to_cluster_membership.csv), [taxonomy terms](https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/SEA-AD-Multiregion-taxonomy/20260711/cluster_annotation_term.csv).

Prepare the five derived tables from the repository root. The original
`disease.csv` supplies pathology and cognition directly.

```sh
python paper_watch/scripts/prepare_seaad_regions.py paper_watch/data
```

Reproduce the three readouts with ParticleGAN 0.10.0, one CPU thread, the
declared three seeds and 300 training updates per fit.

```sh
cd paper_watch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for study in ll_microglia_readout resilience_contrast vulnerability_readout; do
  for seed in 0 1 2; do
    python scripts/run_once.py "test_seaad_${study}" "$seed" 300
  done
done
```
