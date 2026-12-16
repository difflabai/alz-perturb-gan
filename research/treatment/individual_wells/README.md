# Can individual samples fill the missing brain cell tests?

**No. We searched the original samples for all 183 open comparisons. None had the two levels we needed.** Of 24 readings that looked promising on one plate, only three held up on the other plates.

We went back to individual samples from the original gene experiment. Sometimes a sample passed the lab’s quality check even when its group did not. We kept the [original verdicts](../exposure_gaps/current.csv) and checked how often a promising reading held up on a different plate.

## Why a single promising reading isn’t enough

We looked for usable individual samples in neural precursor cells even when the combined result failed quality checks. **None supplied an additional level within range for an unresolved medicine.** Seven of the 183 had one usable level. The remaining comparisons lacked a suitable measurement or a reliable exposure estimate.

Only 3 of 24 initially favorable readings held up on the other plates. Another 29 levels looked favorable only on the other plates. Of 1,286 control wells with solvent alone, 73 crossed the target even though no drug had been added. A single favorable reading is too fragile to fill a gap.

* **Lamotrigine.** At both original levels we had 14 plates with usable samples. Some individual plates crossed the threshold, and both averages fell short.
* **Belinostat.** The result depends on the way we combine readings. Both averages looked favorable after subtracting solvent, and in the study’s combined profiles. The original individual-plate analysis was mixed, and there was a growth warning.

The [separate test in human neurons](../neural/README.md) remains relevant. To move a medicine forward we need evidence of exposure in the brain and preserved neuronal structure or function. These cell results cannot establish improved memory or everyday independence.

## How often did a good first reading hold up?

![In the lung, bone and brain searches, 8 of 19, 23 of 36 and 3 of 24 favorable first readings also cleared the target on the remaining plates.](../../../docs/plates.svg)

| Search | Levels with repeats | First looked promising | Other plates agreed | Within the blood range |
| --- | ---: | ---: | ---: | ---: |
| COPD | 2,531 | 19 | 8 of 19 | 0 of 1 |
| Osteoporosis | 1,791 | 36 | 23 of 36 | 3 of 5 |
| Alzheimer’s | 414 | 24 | 3 of 24 | 0 of 2 |

We picked the first plate by a fixed ordering of its identifier, then compared its result with the average gene pattern on the other plates. Each result here represents a **drug level** in a cell experiment. The last column looks only at first readings above the target within the lower estimate of the free drug level in blood. The numbers are too small to rank drugs. 73 of 1,286 solvent wells crossed the threshold.

At the original levels, eight of the ten medicines still missed on repeated plates. Two had mixed readings. The original study still counts all ten as misses. The earlier [quality check](../exposure_gaps/README.md#repeat-measurements) counted samples behind a published profile. This check asks what the plates themselves showed. Even when they agree, they share the same experiment.

## What changed across all three searches?

We recovered **162 readings for 61 drug and disease comparisons**, covering 57 distinct medicines. That gave us two concentrations to inspect for 45 of the 711 unresolved comparisons. Every one still lacked a repeat at one or both levels. No pair met the gene target twice, even when we allowed a single plate. Using ParticleGAN’s version of the disease pattern reached the same conclusion. These measurements all came from the same study. We still need evidence of benefit in people.

[Each medicine](review.csv) · [Individual results for open comparisons](open_levels.csv) · [Earlier pairs](original.csv) · [Planned tests](plans.csv) · [How often readings agreed](agreement.csv) · [Plan before scoring](https://github.com/difflabai/alz-perturb-gan/blob/aca9661aaae68e12778747ab03f17f312de4b0cc/research/treatment/individual_wells/PLAN.md) · [Reproduction](REPLAY.md)
