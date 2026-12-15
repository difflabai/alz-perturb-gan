# Can we fill the missing measurements for Alzheimer’s?

**We still need measurements in brain cells.** Only seven medicines had lower readings within the estimated blood range for testing the predictions. We found 42 medicines with pairs of lower readings in other cell types that are missing in our neural progenitor cells. The model did not earn enough confidence to use those estimates.

## What happened in other cells?

In a [second dataset](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378), we matched ten medicines by structure. Two with missing comparisons, cimetidine and thalidomide, had two levels within the estimated blood range. Neither produced changes in the intended direction at both levels in both repeats in any of the three cell lines. None of these cells are neurons. These results cannot establish what either medicine would do in the brain.

The [earlier experiment in human neurons](../repurpose/README.md#the-neuron-check) measured amyloid and cell count in cells from a single person. These new measurements add no people. The question is still whether a drug at plausible brain levels preserves the function of mature neurons and ultimately helps people retain memory and independence.

## Could the model tell us what to measure?

We hid **140 lower readings for 31 medicines** and kept a high reading for each. The model learned from 64 other compounds, excluding the test families. We checked all the hidden measurements. We also let each method choose ten medicines to test at one lower level. Of the 31 eligible readings nearest 1 µM, 7 crossed our gene activity threshold.

| Method | Average error, lower is better | Positive readings in ten picks |
| --- | ---: | ---: |
| ParticleGAN | 0.03757 | 3 |
| ParticleGAN repeat | 0.03754 | 3 |
| Best individual method in training | 0.03715 | 3 |
| Regression combining predictions | 0.03854 | 3 |
| Predict the same average for every drug | 0.03698 | 3 |
| Copy the high reading | 0.05158 | 3 |

The comparison chosen in training was the concentration trend. ParticleGAN’s difference in average error versus regression was **−0.00098 (−0.00319 to +0.00108)**. The interval covers zero. The near ties and the ten choices do not support switching to ParticleGAN. For the constant average, ties use drug ID. These are single gene activity readings. The drug search requires both gene and growth results at two plausible concentrations.

There were 24 hidden measurements across 7 medicines within available estimates of free blood levels. That subset is too small for a reliable ranking. We retained 42 pairs of estimates for genuinely unmeasured levels as research questions. **None changed a drug verdict.**

[Registered design](PROTOCOL.md) · [Frozen predictions](https://github.com/difflabai/alz-perturb-gan/commit/a972cb66d32f33e220486259e9d4edec6f96e91b) · [Independent study choices](https://github.com/difflabai/alz-perturb-gan/commit/245f6e7e2c5a83839acde655dd324ad5a2138bf6) · [All errors and ranks](performance.csv) · [Differences by family](paired.csv) · [Measurements](choices.csv) · [Both repeats](replicates.csv) · [All pairs](pairs.csv) · [Reproduce the work](REPLAY.md)
