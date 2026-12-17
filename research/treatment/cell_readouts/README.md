# Did the enzyme result repeat?

**1 of 112 medicines slowed the same enzyme in two tests at two levels. It fell short on rechecking.** Trimethobenzamide looked promising in the first two tests. One additional test picked up the effect only at the higher level. The other found almost no change at either level.

![1 of 112 medicines slowed the same enzyme in two tests at two levels. It fell short on rechecking.](../../../docs/second-reading.svg)

**106 of the 183 drugs missing data** in our Alzheimer’s search had both types of readings. We can use those to challenge a lab finding. They cannot stand in for missing gene or growth results.

[See the one medicine behind the signal](https://difflabai.github.io/alz-perturb-gan/#markerflag) · [All 112 medicines checked](https://difflabai.github.io/alz-perturb-gan/#markerpair) · [Measurements to inspect](follow.csv)

## Did the enzyme result survive?

Pramipexole and risperidone each met the initial rule just once. The higher trimethobenzamide result exceeded even the total blood estimate. The amount of free drug is uncertain. The tests measured an enzyme that breaks down a chemical nerve cells use to communicate. They can’t tell us whether a person’s memory improves or decline slows.

Only 81 of the 112 medicines had two sets of readings within our earlier, lower estimate of how much drug could reach blood. We could line up 65 with repeated gene tests at a similar concentration. None gave us a confirmed signal alongside repeated gene changes and a clear growth test.

## Could we look for harm too?

A one-hour test checked whether the parts of cells that produce energy might be struggling. **13 of 122 medicines** raised a warning at two or more levels on the same drug sample. We could check 92 medicines twice within the lower blood estimate, including 86 with missing evidence. None repeated the warning there. This short test can miss later problems.

We also looked for longer nerve cell branches with a steady cell count. The two usable sets covered three and two medicines. Neither produced a repeated improvement.

Of 16 planned follow-ups that fit our [updated blood check](../active_parent/README.md), 7 had readings near both proposed levels. No paired warning appeared. We also [corrected the timing and measurement labels](TIMES.md) on the older cell health checks.

## Did ParticleGAN help?

Only one of 33 lists picked trimethobenzamide in the first ten among 103 matched medicines. That was an intermediate ParticleGAN run at 750 steps. The final runs missed it. One disputed observation cannot establish an advantage.

We also checked ten choices from each list against the same 113 medicines with a one-hour result. Of those, 7 had a repeated warning at the two levels selected in advance. The final ParticleGAN lists included 1 and 0 warnings. Replacing its generated inputs with measurements gave the same two counts. These models ranked gene responses. This comparison gives us no reason to prefer one for predicting harm.

[Compare all 33 lists](rankings.csv) · [Proposed levels](proposals.csv) · [Check all three projects](CHECKS.md) · [Data and methods](REPLAY.md) · [Return to the decision](../../../README.md)
