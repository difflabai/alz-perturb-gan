# Would better blood measurements change the nerve cell search?

**All 28 drugs with uncertain blood levels need new nerve cell readings.** Even the most generous estimates left us without two usable levels for any of them. No measurement here showed a benefit in memory or everyday independence.

![28 drugs with uncertain blood levels. 28 lacked two levels. 0 had a possible pair. None passed both checks.](../../../docs/free-drug.svg)

[Look up a medicine](https://difflabai.github.io/alz-perturb-gan/#medicines) · [What each drug needs](medicines.csv) · [Study reports](EVIDENCE.md) · [Reproduce the comparison](REPLAY.md)

## What would help?

Nilutamide still needs lower gene tests. Growth data from two labs support checking those levels. A result would help compare 230 pairs of lists. Brain exposure and effects on memory and daily independence are separate questions. [How we counted the comparisons](../what_changes/README.md)

**Lidocaine was the one plan we would change.** It is separate from the 28. In one patch study, changing the estimate of free drug from 30% to 29% lowered the estimated peak from 166.4 to 160.9 nM. The higher proposed gene test at 156.25 nM still fit. A supporting growth result at 164.87 nM no longer did.

A lower pair already in the plan, **2.44 and 0.61 nM**, fits with supporting growth data from two labs. The highest supporting level needed is 2.95 nM. This is a plan for missing lab measurements. Brain exposure, cell function and benefits in people are unknown.

**Pazopanib lost a comparison.** The same total peak gives an estimated 1.329 µM free with the original fraction and 0.053 µM with the alternative. Only the first covers the two gene levels at 1.11 and 0.37 µM. The earlier failure stands under its original assumptions.

## Could we use the readings we already have?

We need two gene tests at different drug levels. If the higher level is within reach in blood, the lower one must be at most half as high. A gene match also needs a separate check of how well cells grew. The amount of drug free to move through the body can be much lower than the total amount in blood.

We looked at the 28 medicines where our first estimate was uncertain or missing. For 12 we had at least an upper estimate. Even at that upper estimate, **10 had no usable level**. For the remaining 16 without an upper estimate, we allowed the entire range in the lab. That deliberately generous assumption lets us ask whether finding better blood data could help.

| Among the 28 with uncertain blood levels | Drugs |
|---|---:|
| No pair, even in the most generous scenario | 28 |
| A possible pair, still missing repeats | 0 |
| A possible pair with two plates at each level | 0 |

The nerve cell data often contain a single high reading. A blood measurement cannot fill in a second gene test. We used the individual wells for these counts. [Check each level and the averaged results](gaps.csv). The original unresolved outcomes stay open.

**At least 76 more readings** would be needed for two plates per level in this group alone. That adds to the [earlier minimum of 598](../equal_repeats/README.md) for drugs with a positive blood estimate. A plate can carry many readings. Repeating one does not add a donor.

## What if the binding estimate is wrong?

We could apply a second source of blood protein binding information to **93 of 193 medicines**. This overlaps the group above. We held total drug constant and tried the alternative estimates of the fraction free in blood. The available pairs changed for 1 drug using the averaged gene profiles and 1 using individual wells.

| Drugs with two averaged gene tests within reach under at least one estimate | Count |
|---|---:|
| With earlier sources | 6 |
| Gained with the other estimates | 0 |
| Lost with the other estimates | 1 |
| With the other estimates | 5 |

Neither the measured scores nor the ParticleGAN scores gave us a drug that passed both checks under the other estimates. Some sources may reuse earlier measurements. [Compare estimates by medicine](drugs.csv) · [Check the sources](sources.csv)

We also rechecked 14 of the [24 proposals with growth data](../active_parent/README.md). 10 had a pair we had provisionally kept. Nine pairs still fit. We would move lidocaine to the lower pair. We left the other proposals with their recorded evidence. [Check each plan](plans.csv) · [See each group](study_groups.csv)

These are comparisons of existing data. A peak in blood does not tell us how much drug reaches the brain, how long it stays there or what harms patients might experience.
