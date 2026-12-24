# What changed when the critic compressed the genes?

**The generator learned a close match to its own encoder's average on training cells. That advantage disappeared with a different encoder.** This was an [exploratory check](GEOMETRY_PLAN.md) after the negative [benchmark](BENCHMARK.md). It helps distinguish a model-specific fit from an improvement that transfers to a new measurement.

## Use a second encoder to check the first one

For each generator, take the same 512 simulated cells per stage and measure how far their mean is from the training donors' stage means. Use four different descriptions of each cell. In the first two columns the encoders differ only in training seed. Both saw the same measured training cells. We rotate the five seeds in a circle, so each encoder appears once as the matched observer and once as the alternate observer. The generator trained with PCA has no matched JEPA encoder of its own. We use the JEPA encoder with the same seed for that comparison.

| Three-fold generator | JEPA, same seed | JEPA, next seed | PCA | All genes |
|---|---:|---:|---:|---:|
| JEPA at 750 updates | 0.0759 | 0.1519 | 0.1675 | 0.1627 |
| JEPA at 1,500 | 0.0804 | 0.1681 | 0.1909 | 0.1916 |
| JEPA at 3,000 | **0.0639** | 0.1751 | 0.2098 | 0.2151 |
| PCA at 3,000 | 0.1522 | 0.1511 | **0.0627** | 0.1790 |
| Reconstruction at 3,000 | 0.1390 | 0.2036 | 0.2370 | 0.2388 |
| Raw counts at 3,000 | 0.2320 | 0.2318 | 0.2027 | **0.1008** |

Each column is RMSE within that description, with lower values indicating a closer match. The scales differ across columns. **The order of PCA and JEPA reverses** when the JEPA observer changes. On measured cells from held-out people, the matched JEPA score was essentially tied between JEPA and PCA generation (0.3984 and 0.3989). With the other JEPA encoder, those errors were 0.4150 and 0.3984. In the historical design the matched and alternate JEPA measurements of the JEPA generator on training data were 0.1989 and 0.2727.

These measurements use encoder outputs. The actual critic also sees bag-level variation and Fourier summaries, and learns a decision function. This test cannot establish deliberate exploitation of one particular feature. [All checkpoint errors for means and standard deviations](results/coordinates.csv)

## Did errors occur only in the discarded directions?

No. We can identify a part of the input a frozen encoder cannot see. The first operation forms 128 weighted sums of the 2,000 standardized log values. Changes perpendicular to all 128 weight vectors leave those sums unchanged. Any later processing gets the same input. This linear fact does not imply that every such changed vector could come from a cell.

Using the same 128-dimensional subspace for every generator in a fold and seed, we split the **full** held-out squared error at 3,000 updates into two additive parts.

| Generator | Inside JEPA's first layer | Perpendicular to it | Total |
|---|---:|---:|---:|
| JEPA | 0.027107 | 0.051512 | 0.078619 |
| PCA | 0.021565 | 0.042839 | 0.064404 |
| Raw counts | 0.016802 | 0.020309 | 0.037111 |

Both parts got worse with JEPA. The first layer alone cannot explain the failure. Nonlinear normalization, later compression, training dynamics, depth and the approximated count gradient all remain possible contributors. We verified that the components add back to the main result for every model and checkpoint. [Projections for five maps](results/projection.csv)

## A check that needs no encoder

How many of the 2,000 genes have at least one recorded molecule in a cell? Set a low-count cutoff at the first percentile of real training cells in each fold. Average measured cells within people, people within stage and stages equally. Use the matching weights for generated cells. The raw totals in the [coverage table](results/coverage.csv) weight cells differently.

| Three-fold sample | Mean detected genes | Below the training cutoff |
|---|---:|---:|
| Real held-out cells | 124.9 | 1.03% |
| Raw-count generator | 118.6 | 1.71% |
| PCA generator | 111.2 | 4.51% |
| JEPA generator | 100.2 | 7.40% |
| Reconstruction generator | 93.6 | 9.83% |

The historical JEPA generator also produced many cells below the training cutoff (10.88% versus 0.95% for held-out cells). These results can reflect measurement depth, composition and count modeling. They give a concrete reason to check future generators outside the representations used for fitting. No treatment was assigned.

[Implementation](geometry.py) · [Independent donor audit](audit.py) · [Reproduction](REPLAY.md)
