# Do the measured stages help predict a new donor?

**For the 2,000-gene profiles in this study, the simple predictor did better when it ignored stage.** The held-out error was 0.179 using a single mean and 0.197 using four means. Splitting the data into stages increased the error by 10.1%. Each prediction used other donors only. This is a warning about inferring treatment effects from a broad stage difference.

| Measured predictor | Profile RMSE ↓ | Error with its stage differences removed ↓ | Other label assignments doing as well, out of 23 |
|---|---:|---:|---:|
| All training donors averaged | 0.17892 | 0.17892 | 23 |
| Separate training mean for each stage | 0.19701 | 0.18118 | 20 |
| Mixture chosen on training donors | 0.17892 | 0.17892 | 23 |

The first row gives each training donor equal weight. The middle row's second number uses the *same four predictions* averaged according to the evaluation weights in each fold. The two common means can differ because there are many more people in the High group. This second number diagnoses how a predictor uses stage. We did not use evaluation weights to train a predictor.

## Could averaging have concealed a small, reliable stage effect?

We allowed a mixture between the stage mean and the overall mean. Each training fold chose its weight by leaving out one training donor at a time. With weight restricted to the range from zero to one, [all three folds chose zero](results/shrinkage.csv). The direction held up in a second computation from the rebuilt counts using double precision. The unconstrained weights were −0.056, −0.110 and −0.022. Negative weights in a sample this small are no reason to invert the biological interpretation.

The stage label also performed poorly in two controls.

* When we kept the four measured predictions fixed and reassigned their labels, 20 of 23 other assignments did at least as well. The same assignment applied to all three folds.
* When we [shuffled labels and refit the measured predictors](results/permutation.json), 13,782 of 20,000 rearrangements did at least as well as the recorded labels. Shuffling made stage-specific predictions 9.08% worse than pooling at the median. The central 95% ranged from 4.85% to 13.48% worse. The same individual kept the same shuffled stage across every fold.

These are checks on a noisy predictor. The reference group contains only four donors. Diagnosis is associated with other differences between people, and this test leaves those differences uncontrolled. The 37 donors are the same development cases used for earlier research. [A specific signal such as CLEC5A](MARKER.md) can recur in another cohort even if the average of thousands of genes provides little reliable stage information.

## What can a generator add?

We separate its error into variation among people at the same stage and fold, error in the overall mean, and error in the stage differences around that mean. Squared components add to the squared profile error. If better predictions come entirely from getting the overall mean right, a generator can look more accurate while conveying little about stage. Any comparison based on a simulated difference needs evidence that the stage information itself transfers.

In the [final comparison](BENCHMARK.md), keeping the stage differences increased error for **every** generator relative to its own average.

| Generator | Error using stage | Error replacing all four predictions with their common mean | Other assignments doing as well, out of 23 |
|---|---:|---:|---:|
| Raw counts | 0.19264 | 0.19143 | 8 |
| PCA | 0.25378 | 0.23639 | 20 |
| JEPA | 0.28039 | 0.25639 | 22 |
| Reconstruction | 0.30049 | 0.27432 | 22 |

The raw-count critic's differences between stages were small (root mean square 0.0235 compared with 0.1042 measured). JEPA's were closer in size (0.1103), but their direction had a cosine of −0.0315 with the measured differences. Even large simulated contrasts gave little guidance on how profiles differed in held-out people.

[Plan](STAGES.md) · [Decomposition table](results/components.csv) · [Computation](stages.py) · [Reproduction](REPLAY.md)
