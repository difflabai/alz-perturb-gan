# Can we skip some repeat tests for Alzheimer’s?

**Keeping the strongest ten first readings lost about three in ten signals. Cutting the list in half lost about four in ten.** Of 169 medicines, 12 looked promising on a first plate. Only two did again on a second plate. Neither had a clear growth check.

For a [stricter comparison](../repeat_pattern/README.md), we held out entire lab plates as well as drug families. This left 153 medicines at 10 µM. Belinostat and scopolamine repeated at 10 µM. Neither level fit the earlier blood estimate. Belinostat had a growth warning and scopolamine lacked a growth check.

![Keep every positive, up to ten or half. Retained 100%, 68.7%, 61% of double positives respectively.](../../../docs/repeat-value.svg)

[Look up the medicines](https://difflabai.github.io/alz-perturb-gan/#repeat-value) · [First and second readings](medicines.csv) · [Change the budget](expected.csv)

We measured how often a change in gene activity in early nerve cells showed up again. We compared medicines at the same concentration, 10 micromoles per litre (µM). This amount may exceed what reaches the blood. A positive means the gene change passed the lab threshold.

**Belinostat raised a growth warning. Scopolamine lacked a growth test at this level. Among all 17 medicines with repeated readings within the blood estimate, five reached our target twice at some level. For belinostat only four of nine plates passed at each of two levels. The higher one raised a growth warning.** Blood measurements can’t tell us how much reached the brain. A gene change in these cells doesn’t establish a memory benefit. [See the earlier growth and concentration checks](../equal_repeats/README.md).

## Would ten tests really be enough?

Choosing the ten strongest first readings in our original replay caught both double positives. That depended on which plate came first. We varied the order of the plates 5,000 times, keeping shared plates together. Each time we repeated only the strongest positive first readings up to the stated limit.

| Rule | Average repeat tests | Double positives kept | Replays missing at least one |
|---|---:|---:|---:|
| Check every positive | 15.7 | 100% | 0% |
| Up to ten | 9.8 | 68.7% | 44.14% |
| Stronger half | 8.1 | 61.0% | 57.80% |

Each replay uses the same experiments. We also calculated the answer directly if each medicine draws its plates independently. Taking up to ten retained 68.8% of double positives. [All the replays by rule](shuffles.csv) · [How we varied the order](SENSITIVITY.md)

## What did the models add?

Learning how much to trust the first reading reduced average squared error by **45%** compared with copying it. The combined regression was about 1% worse than the simple forecast. Both ParticleGAN runs were about 6% worse. Neither ParticleGAN run beat both regressions. A more accurate forecast across all medicines doesn’t guarantee that we can find the few repeat positives.

| Forecast | Error × 1,000 ↓ | Double positives in first ten | Kept when repeating half |
|---|---:|---:|---:|
| Use the first score | 2.337 | 2 of 2 | 61.0% |
| First score and concentration | 1.290 | 2 of 2 | 61.0% |
| Other data only | 1.315 | 0 of 2 | 48.4% |
| Combine all inputs | 1.302 | 0 of 2 | 47.4% |
| Use measured replacements | 1.303 | 0 of 2 | 47.0% |
| ParticleGAN, retry | 1.368 | 0 of 2 | 42.5% |
| ParticleGAN, second run | 1.366 | 0 of 2 | 26.8% |

The error uses **every possible first and next plate** at 10 µM, giving equal weight to each medicine. The ten choices use the one original order, including first negatives if fewer than ten passed. The last column uses the 5,000 replays. The method with other data only uses chemical features and predictions from other cells, including CellGemma. We tested ParticleGAN as a way to combine those with the first plate and drug concentration. The two runs used seeds 22 and 251.

The first run needed a retry in a different example order. Both runs finished on the released library. We kept the failures and tested each run with generated inputs replaced by their measured counterparts.

[All forecasts and paired uncertainty](metrics.csv) · [Budgets and misses](budget.csv) · [Model checks](REPLAY.md)

## How much could we compare?

Of **191 medicines** with repeats somewhere, 170 had all the inputs for these models. At 10 µM, 169 had two or more plates, including 39 with plates from at least two archive projects. Below 10 µM, we could compare 31 medicines at 151 measured drug levels. Within the blood estimates the common set covered 15 medicines and 41 drug levels. The sets overlap.

These results let us compare forecasts today. They add no missing measurements to the [two-level treatment screen](../parent_levels/current.csv) and do not show that a medicine helps people. [Full counts](coverage.csv) · [Plan](PLAN.md) · [Replay and limitations](REPLAY.md)
