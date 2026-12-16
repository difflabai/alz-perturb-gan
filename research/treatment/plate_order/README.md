# Can we trust the drug order in the Alzheimer’s study?

**The lab itself agreed on the order only 54% of the time.** Guessing averages 50%. We could compare all 169 medicines with another drug tested alongside them. Neither ParticleGAN list found a repeat signal. This screen cannot tell us which drug would preserve memory.

![Lab repeats agreed on the order 54% of the time at the high level and 56% at lower levels. The two ParticleGAN runs agreed 50.0% and 51.5% of the time at the high level.](../../../docs/order.svg)

We paired medicines tested at the same level on the same lab plates. We asked which drug moved gene activity further in the direction we wanted. The first row shows how often the plates agreed with each other. The other rows show how often a model matched the lab. **A larger gene change can reflect harm.**

## What did the ten choices buy us?

We trained ParticleGAN to propose ways to combine 16 scores so we could rank two drugs tested side by side. We gave each method the same medicines and ten choices. A signal had to clear the [gene threshold](../individual_wells/cutoffs.csv) on the first plate and again on the other plates taken together. The lower test uses each drug’s highest repeated concentration in the lower panel. This is a check on the models. Drug levels can exceed the blood estimates.

| Repeat signals in ten picks | High level · 169 drugs | Lower levels · 31 drugs |
|---|---:|---:|
| ParticleGAN 1 | 0 | 0 |
| ParticleGAN 2 | 0 | 0 |
| Average of other cells | 1 | 0 |
| Regression | 0 | 0 |

At 10 µM, only belinostat and mycophenolate mofetil gave a repeat gene change. Both reduced the growth signal. The average of other cell measurements found belinostat in ten picks. Neither new ParticleGAN list found either drug. A model using one cell line, MCF7, matched 56% of the comparisons and missed both signals.

No medicine showed a repeat gene change at any of the 140 lower levels. Only nine had a lower measurement within their estimated free blood range. A peak in blood cannot establish how much of a medicine reaches the brain.

[All methods and counts](yield.csv) · [Drug results at the selected levels](selected.csv) · [Every measured lower level](levels.csv)

## Where is the comparison still weak?

* At 10 µM we matched **169 of 169** medicines with at least one partner. The two drugs had to come from different chemical families and share at least two plates. The 3,472 comparisons used 151 chemical families and 70 lab plates. A drug gets equal weight however many partners it has. These are repeat measurements of cells. They add no new people.
* The order repeated **54%** of the time, with a 95% interval of 48–60% when varying the weight of whole chemical families. At lower levels, we could match 30 medicines. Only 23 medicines could be compared after both drugs moved to different positions on the plate. The order repeated 53% of the time. At the lower levels within blood estimates and with adequate growth nearby, just eight medicines could be compared. Agreement was 64% with an interval from 36% to 89%.
* Removing measurements from other cell types gave 48.6% and 48.5% agreement. Keeping them gave 50.0% and 51.5%. With measured cell profiles in place of generated ones, agreement was 50.1% and 51.5%. These readings are too close to choose a winner. Against either regression or the simple average of other cells, the paired uncertainty intervals for the two ParticleGAN runs included zero at 10 µM.
* We also tested 93 previously ranked compounds outside our product lists. The two new ParticleGAN lists each found zero repeat signals. There was no reliable gain in repeat hits across the comparisons.

## Are two drug levels backed by two growth tests?

Of 140 lower gene measurements with repeats, **33 for 9 medicines** were within our estimates of free drug in blood. 29 had adequate growth recorded nearby. Those matches used only **22** different drug and growth-level combinations.

As an extra check, we examined all pairs at least twofold apart. 7 medicines had a pair with two different nearby growth readings at or above the minimum. Requiring both growth levels to be within the blood estimate and at least twofold apart left 7. Requiring each growth test to be within a factor of 1.25 of its gene test left **1**. No pair backed by two different adequate growth readings also met the repeat gene target twice.

[Check the growth matches](shared_growth.csv) · [Counts](growth_counts.json) · [Model comparisons](orders.csv) · [How we tested it](REPLAY.md)

**What would help next?** The first question is whether the same medicine gives a consistent change in a different experiment with independently sourced nerve cells. Evidence about memory and daily independence would still require observations in people.

[Full medicine search](../../../README.md) · [What the original 33 rankings found](../shared_tests/README.md)
