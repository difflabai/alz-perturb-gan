# SEA-AD readouts with donor-grouped inference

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
