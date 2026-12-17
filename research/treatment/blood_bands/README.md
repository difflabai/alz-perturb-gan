# Did we find more comparisons near likely blood levels?

**No extra pairs in the nerve cell tests.** Only seven medicines had comparable readings near their estimated blood levels. All five of the clearest comparisons reversed order on repeat.

![We can check 27 drug pairs at identical levels and 0 more at similar fractions of the two blood estimates.](../../../docs/blood-bands.svg)

[Look up all 27 pairs](lookup.csv) · [Which medicines had data?](coverage.csv) · [Gene results](levels.csv) · [Growth results](growth_sources.csv)

## What changed for Alzheimer’s?

We found 20 pairs near the estimated peaks. All 20 could already be compared at an identical concentration elsewhere in the data. Five comparisons are far too few to transfer the rule to other medicines.

Across all qualifying levels, idelalisib at 0.12 µM was the only case with at least two plates over both the direct and ParticleGAN cutoffs. This reading fell just below the quarter-peak floor. The 0.04 and 0.37 µM readings in the same cell group, NPC.CAS9, each missed on all three plates. [The drug-free comparison](../solvent_repeats/README.md) also found no repeat at a second level.

The extra growth screens left ten of the 20 pairs with no warning. All three of the clearest orders in that smaller set also reversed. We still need evidence of a benefit for memory and everyday independence.

We have no evidence from these comparisons that a treatment preserves memory or independence.

## How did we get more out of the lab tests?

The same concentration can be too high for one drug and well within reach for another. We matched readings at similar fractions of the estimated peak level of free drug in blood. Both had to be between a quarter and the full peak. One fraction could be at most twice the other. Neither estimate tells us how much active drug reaches the tissue.

The exact comparison uses the same concentration for both medicines anywhere within their estimated limits. The new comparison can use a different concentration for each drug. A pair can qualify both ways. We counted 20 such pairs once. The chart combines both sets.

| Which pairs? | Clearest quarter | Drugs kept | All pairs correct | Quarter correct |
|---|---:|---:|---:|---:|
| Same concentration | 7 of 27 | 6 | 29.5% | 0.0% |
| Similar fraction of peak | 5 of 20 | 5 | 35.2% | 0.0% |
| Four different plates | 5 of 17 | 5 | 41.2% | 0.0% |
| Fits both peak estimates | 4 of 15 | 4 | 26.7% | 0.0% |
| Upper half only | 2 of 6 | 3 | 0.0% | 0.0% |
| No quarter floor | 7 of 26 | 7 | 38.1% | 39.3% |

The clearest quarter has the largest difference between the two first readings. We then checked which scored higher on another plate. Each drug gets equal weight. We could match 17 pairs to drug-free wells. With so few drugs, the middle 95% of drug-free quarter accuracies covered the full 0% to 100% range. No method had enough evidence to change the next treatment decision.

## Could ParticleGAN improve the comparison?

On 20 eligible comparisons the measured ranking got none of the five clearest orders right. The two fixed ParticleGAN searches got 0% and 27% with equal weight per drug. These results are based on too few drugs to judge the models.

| Method | All pairs correct | Quarter correct | Drugs kept |
|---|---:|---:|---:|
| Direct score | 35.2% | 0.0% | 5 |
| Solvent adjustment | 30.0% | 0.0% | 5 |
| ParticleGAN pattern | 24.8% | 0.0% | 6 |
| CellGemma measured | 59.5% | 60.0% | 6 |
| CellGemma generated | 59.5% | 54.2% | 6 |
| Other cells | 44.8% | 40.0% | 5 |
| Measured regression | 35.2% | 44.4% | 6 |
| Regression | 34.8% | 25.0% | 6 |
| ParticleGAN search 1 | 24.8% | 0.0% | 6 |
| ParticleGAN search 2 | 40.0% | 26.7% | 5 |

The pattern uses the ParticleGAN version of the disease score. The searches combine multiple signals, including CellGemma, with the weights already learned in the [high-level comparison](../close_calls/README.md). Each method could choose its own quarter. We kept missing predictions out of this table. A reliable order could help us decide which readings to repeat. It cannot fill in the missing drug tests.

[Study plan](PLAN.md) · [Additional checks](GROWTH.md) · [Drug-free pairs](background.csv) · [Uncertainty](ranges.csv) · [Reproduce](REPLAY.md)
