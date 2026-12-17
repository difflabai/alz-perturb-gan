# Is an early prediction good enough?

**If a 24-hour reading exists, use it.** Waiting for that reading cut the mean squared error of the 16-hour reading by 53–70%. When only eight and 16 hours were available, a simple regression combining those readings across both cell lines reduced the same error by 13–22%. Inside the lower blood estimate the reductions were 46–61% and 6–8%, respectively.

We held out 282 drugs across 233 chemical families. We predicted the average of the 32- and 40-hour readings separately for each test. All methods used the same medicines and concentrations. We weighted each medicine equally. The 24-hour comparison uses a later observation than any other row and is shown separately. These are cell readings and cannot establish treatment benefit.

## What to prioritize with ten places

We kept one concentration per drug, the highest selected level below our warning threshold at both early times. Each method chose ten medicines in each column. A hit is a warning at both 32 and 40 hours in the same test at that concentration. More hits means the method found more delayed problems.

| Rule | Kidney metabolism | Kidney membrane | Liver metabolism | Liver membrane |
|---|---:|---:|---:|---:|
| Warnings available among 282 | 48 | 20 | 10 | 35 |
| 16-hour reading | 7 | 5 | 6 | 6 |
| Combined early regression | 7 | 8 | 7 | 10 |
| Trees on early data | 8 | 8 | 7 | 9 |
| Trees with measured representations | 8 | 8 | 9 | 10 |
| Trees with all representations | 6 | 8 | 8 | 10 |
| ParticleGAN, seed 22 | 2 | 3 | 2 | 4 |
| ParticleGAN, seed 251 | 3 | 3 | 1 | 6 |
| Later comparison at 24 hours | 10 | 9 | 10 | 10 |

This does **not** mean 39 independent confirmations. The 24-hour choices found 29 distinct medicines across the four tests. The same samples are measured repeatedly. Most high levels are outside the blood estimates.

Within the earlier lower blood estimate, we could rank 211, 211, 212 and 212 drugs. There were eight, zero, one and three new warnings. The combined early regression picked up seven, zero, one and two. The later reading found seven, zero, one and three. Neither final ParticleGAN ranking found any in range. We cannot compare detection where there were no warnings.

## Forecast accuracy

Lower is better. Numbers below are mean squared errors in squared signal points. Scores use values capped at ±100 for prediction. The warning counts always use the uncapped observations.

| Rule | Kidney metabolism | Kidney membrane | Liver metabolism | Liver membrane |
|---|---:|---:|---:|---:|
| 16-hour reading | 73.2 | 59.6 | 32.5 | 152.5 |
| Regression on the same cell line | 65.1 | 54.2 | 25.5 | 121.7 |
| Regression on both lines | 63.4 | 49.8 | 25.2 | 118.2 |
| Regression plus measured representations | 66.3 | 49.7 | 25.2 | 117.2 |
| Trees on early data | 60.8 | 52.3 | 25.9 | 104.7 |
| Trees with measured representations | 62.6 | 52.7 | 26.3 | 107.1 |
| Trees with all representations | 62.4 | 52.5 | 26.6 | 107.6 |
| ParticleGAN, seed 22 | 185.6 | 111.5 | 66.3 | 242.4 |
| ParticleGAN, seed 251 | 195.8 | 125.1 | 63.4 | 288.5 |
| Later comparison at 24 hours | 21.7 | 28.2 | 13.4 | 55.7 |

The early regression on both lines improved on the unadjusted 16-hour reading in all four comparisons. The 95% intervals for those reductions were 5.28–15.84, 3.28–17.34, 3.46–12.32 and 16.41–55.52 squared points from 5,000 paired resamples of drug families. Compared with using one cell line in a regression, adding the other line helped on average, but two intervals included no change. These are descriptive estimates and do not adjust for trying multiple models.

We started with 193 development drugs in 180 families. Increasing the number of families to 45, 90, 135 and 180 gave errors of 126.7, 122.1, 119.0 and 118.2 for the combined early regression on the liver membrane test. The other endpoints changed little over the last two increments. [All training fractions and matched concentrations](scores.csv.gz) include less favorable results.

## Did connecting the models help?

We refit regression on similarities in the [archived representations](../growth_transfer/model.py), including CellGemma’s drug and cell inputs, chemical features, assay networks and the generated cell inputs. We then combined the resulting estimates with the early measurements. Every drug used to train the second stage got first-stage predictions from models that left its entire family out. No later reading from the held group contributed. General pretraining could have included related public material.

**ParticleGAN did not improve the forecast.** The final proposals had more than twice the error of the combined early regression on every endpoint. Adding generated inputs to measured ones in the full regression changed little and increased error slightly in all four cases. We counted both final runs even when an earlier step or a fresh random draw did better. The proposal search used three folds for fitting and two for selection. We also recorded regressions and trees with just those three fitting folds.

Four of eight training runs had a numerical failure. Following the [plan](PLAN.md) we reversed the example order for those four. Both liver membrane fits needed this retry, as did kidney membrane and liver metabolism with seed 22. All eight finished with the unmodified [ParticleGAN 0.18.1](https://pypi.org/project/particlegan/0.18.1/) wheel and the ALZ unified_v17 recipe. There was no precision fallback. These findings apply to this specific way of combining inputs.

[Prediction errors and hit counts](methods.csv) · [Paired intervals](contrasts.csv.gz) · [Names in every ten](rankings.csv.gz) · [Methods](REPLAY.md) · [Local decision](README.md)
