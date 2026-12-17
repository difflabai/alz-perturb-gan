# Did more blood studies fill in the missing test?

**We found more evidence for one metformin concentration. We still lack a second one.** Fifteen studies reported blood levels high enough for one existing test. Just one of five lab plates showed the gene change.

![Metformin. 35 of 59 blood estimates cover the same test. One of five plates cleared the gene target.](../../../docs/study-peaks.svg)

[See the 2 medicines](https://difflabai.github.io/alz-perturb-gan/#peakgroup) · [Study groups](readings.csv) · [Lab results](levels.csv) · [What changed for each medicine](medicines.csv)

## Does the metformin signal hold up?

**Only one of five plates showed the gene change.** When we combined the readings, the scores against both the measured pattern and the ParticleGAN pattern cleared the cutoff. When we checked the plates separately, just one cleared both. Giving equal weight to the individual plate summaries also put both scores below their cutoffs. Cell growth at this level is unknown.

* **One concentration.** The only qualifying lab level was 10 µM. Our [earlier estimates](../media_limits/sources.csv) of free drug in blood were 7.9 and 13.9 µM. The higher one already covered this test. We found 35 of 59 additional group or visit summaries that could cover it, with at least one in each of 15 studies. All 35 point back to the same lab measurement.
* **A large assumption.** This comparison treats the reported mass as metformin and assumes [negligible binding](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=cce3253c-0d18-4c77-8b5c-79bafd5f9ed8). If it was the mass of the hydrochloride, 19 of 59 would cover the lab level. Halving the original estimates leaves one. Neither change supplies a second concentration.
* **The brain is a separate question.** A [small memory study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5476214/) found mean fasting concentrations of 952 ng/mL in plasma and 96 ng/mL in spinal fluid, about 7.4 and 0.74 µM. These were fasting measurements. Neither measured the peak inside brain cells. The [word-list results](../paired_trials/README.md) didn’t establish a memory benefit.

## What about the other studies?

**Vandetanib** could reach two lab levels in 20 of 21 summaries from [a cancer study](https://clinicaltrials.gov/study/NCT01586624?tab=results) only if enough of the drug stayed free. None covered both across the full binding range. Every possible pair within that range missed the gene target. An [earlier source](medicines.csv) already allowed a conditional comparison. We also set aside two temozolomide results because we could not settle route and binding.

The next useful evidence for metformin would be a repeatable change at a lower level relevant to the brain, with a growth check. More blood peaks alone cannot supply it. The 33 top-ten lists still have the same missing comparisons.

## What counts as a comparison?

We looked for studies that reported how much of a medicine reached blood. For each group, we estimated how much was free to act. We asked whether even the lower estimate covered two lab concentrations at least twofold apart. We checked the gene response against the same two patterns, one from measured cells and one from ParticleGAN. Both use the same drug readings.

Of 183 incomplete cases, 100 had a peak lead in this search. After review we kept **80 group or visit summaries across 16 studies for 2 medicines**. People can appear more than once. None gave a reliable pair. A separate calculation using individual wells gave no pairs.

**The main count hasn’t changed.** A peak in one group can answer a narrower lab question. It cannot erase lower measurements, demonstrate sustained exposure in the affected tissue or tell us whether a medicine helped people.

[Original question](PLAN.md) · [Counting rules](CRITERIA.md) · [Sources and checks](REPLAY.md) · [Back to the report](https://difflabai.github.io/alz-perturb-gan/)
