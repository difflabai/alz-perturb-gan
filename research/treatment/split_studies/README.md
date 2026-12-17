# Which missing Alzheimer’s tests could wait?

**We can put 10 readings on hold.** For five medicines, a repeated miss at one level means that measuring the other level can’t make that pair pass. **Keep all 16 planned follow-ups.** Each tests other levels. We found no new evidence of benefit for memory or daily function.

![Of 598 plate readings needed for full coverage, 10 could be put on hold and 588 remain. This applies only if we keep the same drug levels.](../../../docs/split-studies.svg)

[Look up any of the 183 incomplete medicines](lookup.csv) · [Current follow-ups](../active_parent/README.md) · [Methods and checks](REPLAY.md)

## What does a repeated miss tell us?

A drug has to move gene activity far enough at **both** levels. We would put a pair aside only if at least two plates tested a level, every plate missed on both the original and ParticleGAN comparisons, and the combined result also missed on both. We keep the original levels and all their measurements. A different pair or a fresh study could give a different answer. [Missing results stay missing](../parent_levels/current.csv).

Caffeine missed on nine plates at the same level. A new lower level alone could not make this pair pass. Different levels would be a new comparison.

| Of the 183 incomplete medicines | Medicines |
| --- | ---: |
| Have a usable blood estimate and verified identity | 153 |
| Have any nerve cell reading in range | 7 |
| At least one selected level missed repeatedly | 5 |
| Of those, miss repeated across two study projects | 1 |

5 need a second level and 0 need repeats at levels already tested. **5 × 2 + 0 = 10** readings that could wait. The same fixed comparisons still miss across the earlier blood range. Halving our lower blood estimate would leave only 4 of these decisions at the same higher level. The stricter check across projects leaves caffeine.

## Could different plates change the answer?

The reason to be cautious is clearest here. Four of 14 medicines with enough plates had two positives and two misses at the same level within the blood estimate. The four were belinostat, idelalisib, lamotrigine and olaparib. They were separate from the five incomplete cases.

At all concentrations combined, 18 of 104 medicines with two initial misses could also give two positives at the same level in some ordering. We considered all orders of the existing observations. This is a warning about replacing an old experiment with a new one. One plate of cells cannot tell us how different people will respond.

[Replays by level and project](replay.csv) · [Other rules](costs.csv)

## Which model comparisons does that settle?

We checked each pair of 33 historical top tens, 528 comparisons. No additional pairs of lists became guaranteed ties. Only procainamide among the five was picked in any of the top tens. These ties concern the gene and growth rules if we keep earlier misses fixed. They do not show that either model chose an effective treatment.

[All list comparisons](differences.csv.gz) · [Totals](methods.csv)

## Can another study supply the missing reading?

Of 34 relevant sample records across seven medicines, 32 matched an existing well and concentration. The two unmatched records were for vandetanib at a level already measured. We kept the old measurements separate and found no new level in that check. [Legacy audit](legacy.csv.gz)
