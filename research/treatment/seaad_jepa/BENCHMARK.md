# Frozen JEPA increased donor error in both comparisons

24 December 2026 · [Study plan](PROTOCOL.md) · [Exact decision](results/decision.json) · [Reproduce](REPLAY.md)

**Stop the proposed CLEC5A edit simulation.** JEPA passed one of ten conditions. It improved over a matched reconstruction network, but predicted held-out gene profiles less accurately than PCA in both designs. It also increased variation across seeds. The result applies to this small frozen encoder and these training settings.

We recovered the original 14,762-cell, 2,000-gene training panel from 33 donors. The historical critic already used principal components. We therefore ran a matched PCA comparison in the original model, then a second comparison with raw counts and three other critics on the wider panel. We replayed the archived checkpoints separately. [Design and code choices](ARCHITECTURE.md) · [All results](results/results.csv) · [By fold](results/folds.csv) · [By seed](results/seeds.csv)

## What happened on the 37 development donors?

Each person was left out once across three folds. Each fold selected its own 2,000 genes on training data. We trained five seeds of each method for 3,000 updates with ParticleGAN 0.20.0, unified_v17. The two measured baselines average people equally in the training split. One ignores stage. The other takes a separate mean within each stage.

![A single average gave the smallest error, 0.1789. JEPA led PCA at 750 updates and lost at both later checkpoints.](results/benchmark.svg)

| Predictor | Profile error ↓ | Not AD | Low | Intermediate | High | Across-seed spread of contrasts ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Average ignoring stage | **0.17892** | 0.1843 | 0.1876 | 0.1737 | 0.1694 | — |
| Raw-count critic | 0.19264 | 0.1997 | 0.2025 | 0.1868 | 0.1807 | 0.0481 |
| Average by stage | 0.19701 | 0.2093 | 0.2144 | 0.1906 | 0.1707 | — |
| PCA critic | 0.25378 | 0.2806 | 0.2655 | 0.2386 | 0.2269 | 0.0589 |
| Frozen JEPA critic | 0.28039 | 0.3159 | 0.2900 | 0.2581 | 0.2530 | 0.1567 |
| Reconstruction critic | 0.30049 | 0.3364 | 0.3132 | 0.2788 | 0.2686 | 0.1707 |

* JEPA's error was **10.49% higher than PCA** (95% interval 9.36% to 11.72% higher). The average over five seeds was worse for all 37 people. The worst stage was Not AD, 12.60% higher. Across-seed spread of the High minus Not AD contrast was 2.66 times PCA's.
* JEPA's error was **45.55% higher than the raw-count critic's** (40.36% to 51.83% higher). Raw counts gave a wider critic input. They are a useful empirical comparator with a different parameter count.
* JEPA reduced error by **6.69% against masked reconstruction** (5.89% to 7.51% lower). This was the one positive condition in the [decision](results/decision.json). The comparison supports keeping the predictive objective if using this small neural encoder.
* At 750 updates JEPA's error was 0.24168 and PCA's was 0.25012. At 1,500 it was 0.26359 versus 0.25368. Selecting the earliest result after inspection would still miss the required 5% gain. Subtracting the estimated simulation variance at 3,000 updates gives 0.28025 versus 0.25366. Finite sampling alone is a poor explanation for the loss.

The [independent float64 calculation](audit.py) reproduced all six final scores, the paired JEPA gains and the uncertainty intervals. In [additional comparisons](results/pairs.csv), raw counts beat stage-specific averages by 2.22% overall and for 20 of 37 people. They **lost to the single average by 7.67%** and beat it for only three people. The stage-blind predictor cannot answer a question about how pathology differs across people. Its performance sets a baseline for predicting the whole profile.

Intervals use 20,000 paired draws of people within stage with the fits fixed. Training sets overlap. The intervals omit variability from choosing other data or refitting. Additional comparisons are exploratory with no correction for multiplicity. There were 4, 5, 9 and 19 people in the four stages. Neither the 17,032 nuclei nor the simulated cells provide additional donors.

## Did this reproduce in the historical design?

Here training used ParticleGAN 0.9.7 with 512 particles and 20,000 updates per seed. The holdout consists of **four previously examined calibration donors**, one per stage. Those four are also part of the wider development study. There is no independent replication claim. The separate sealed cohort remained closed.

| Predictor | Profile error ↓ | Not AD | Low | Intermediate | High | Across-seed spread ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Average ignoring stage | 0.19087 | 0.1491 | 0.2638 | 0.1665 | 0.1618 | — |
| Average by stage | 0.20672 | 0.1733 | 0.2878 | 0.1743 | 0.1664 | — |
| Archived PCA, resampled | 0.25637 | 0.2690 | 0.3152 | 0.2088 | 0.2182 | 0.1332 |
| Fresh PCA | 0.25758 | 0.2695 | 0.3108 | 0.2248 | 0.2135 | 0.1298 |
| Frozen JEPA | 0.37416 | 0.3202 | 0.4230 | 0.3742 | 0.3722 | 0.2282 |

Against fresh PCA, JEPA increased overall error by **45.26%** and High-stage error by 74.28%. Its across-seed spread was 1.76 times PCA's. JEPA trailed at all three checkpoints. One donor per stage cannot support a stage-specific uncertainty interval. See the [paired comparisons](results/comparisons.csv).

## Could models agree and still be wrong?

Yes. We selected the 100 strongest absolute standardized High minus Not AD gene contrasts from training donors. The same training-only list was used for every method on that split. The first percentage is agreement between pairs of seeds. The second is agreement with the signs observed in held-out people.

| Study and generator | Seeds agree | Match held-out signs | High minus Not AD error ↓ |
|---|---:|---:|---:|
| Historical archived PCA | 84.2% | 42.0% | 0.2756 |
| Historical fresh PCA | 72.6% | 43.4% | 0.2598 |
| Historical JEPA | 79.8% | 40.0% | 0.3394 |
| Three-fold PCA | 96.6% | 59.2% | 0.2419 |
| Three-fold JEPA | 93.5% | 59.1% | 0.2705 |
| Three-fold reconstruction | 95.3% | 58.6% | 0.2812 |
| Three-fold raw counts | 70.4% | 57.5% | 0.1902 |

The three-fold training-donor stage means matched 59.7% of held-out signs. The raw generator made relatively small stage differences and recovered little of the CLEC5A shift. Its apparently stable contrasts need that context. Removing each generator's own stage differences reduced overall error for **all four** in the wider study. See the [stage analysis](CONTROLS.md) and [error decomposition](results/components.csv).

## CLEC5A and the archived result

Values below are differences in mean log(1 + counts per 10,000 panel molecules). The within-subtype column averages only subtypes meeting the historical support criteria, using predicted labels. Measured held-out subtype classification had 63.2% macro recall, which limits that check.

| Historical result | Pooled shift | Positive seeds | Within subtype | Positive seeds within subtype |
|---|---:|---:|---:|---:|
| Archived models, fresh draws | +0.3904 | 5/5 | +0.4520 | 5/5 |
| Fresh PCA | +0.1663 | 4/5 | +0.2810 | 4/5 |
| Frozen JEPA | +0.2056 | 4/5 | +0.1881 | 3/5 |

Resampling the archived models closely reproduced the [original pooled estimate](../../../analysis/primamente_gene_inference_exploratory_ranking_20261108.json) of +0.3877. A fresh fit changed the result even with PCA. The new fits used a common CPU and GPU split, which changes random streams and rounding relative to the archived models. The original 33 training donors showed +0.4784. The individual calibration pair went the opposite way. The fresh historical JEPA failure was seed 1 at −0.0079. At both earlier checkpoints all five were positive. A weak sign alone would be an unreliable stopping rule.

In cross-validation, all 15 fold and seed combinations were positive for PCA, JEPA and reconstruction. The raw arm was positive in 10 of 15. Pooling predictions over people within each stage, JEPA predicted detection in 4.78% of Not AD cells and 13.06% of High cells versus 7.78% and 17.63% measured. The mean absolute detection error per held-out person, with stages weighted equally, was 8.38 percentage points for JEPA, 7.44 for PCA and 7.03 for measured stage averages. [Detection table](results/detection.csv) · [Detection methods](CHECKS.md)

The [gene comparison with PsychAD](EXTERNAL_PLAN.md) used 1,340 common symbols. We compared historical mean contrasts across seeds to Alzheimer minus control log expression. Measured SEA-AD training contrasts had the highest Spearman correlation (0.421), followed by fresh PCA (0.271), archived PCA (0.270) and JEPA (0.229). Their respective agreements on the training-selected top 100 directions were 86%, 79%, 78% and 80%. The brain regions, phenotypes and normalization differ. The [marker analysis](MARKER.md) describes a measured association. A medicine may alter a marker without preserving cognition. [Transfer table](results/transfer.csv)

## Measurement, resources and limits

Profile error is root mean squared error of average log expression in training standard deviation units. We average squared error over genes, seeds and people within stage, then over stages equally, then take the root. Contrast spread is the root mean of per-gene across-seed sample variances, equally weighting folds. Smaller values are preferable only when the signal is retained. Four stage means in a fold can be dominated by very few people. The underlying microglia selection includes perivascular macrophages.

We finished 70 new fits and 380,000 updates. Each of 75 models, including the five archived models, supplied samples at three checkpoints. We simulated 65,536 cells per stage at each final checkpoint and 8,192 at each earlier checkpoint. The [training records](results/training.csv) include starting digests, gradients and final weight hashes. Peak allocated CUDA tensor memory per process was at most 449 MiB in historical training and 118 MiB in cross-validation. These figures exclude driver, process and host overhead. Overlapping training runs summed to 24.2 process-hours on shared CPUs and two RTX A6000 cards. Load varied substantially. The times do not support a speed comparison.

[Why a model can match its own encoder and miss the genes](GEOMETRY.md) · [Architecture and atlas scaling](ARCHITECTURE.md) · [Control experiments](ENCODER.md) · [Public arithmetic checks](verify.py)
