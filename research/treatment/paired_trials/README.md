# Did metformin help people with early memory loss?

**A 20-person trial didn’t confirm a memory benefit.** Everyone tried metformin and placebo. The word-list tests showed no clear advantage. People did better on one timed task out of many tests. Daily function showed no clear change.

![No clear gain on word lists. Difference +0.31 and 95% range −1.17 to +1.79 for word list learning. Difference +0.23 and 95% range −0.23 to +0.69 for word list recall. The authors compared each person’s results on metformin and placebo. Positive numbers favor metformin. We estimated 95% confidence intervals from the published analysis.](../../../docs/trial-check.svg)

[Explore the results](https://difflabai.github.io/alz-perturb-gan/trials.html) · [Trial groups](pairs.csv) · [How to check the numbers](REPLAY.md)

## Did we find more comparisons?

**Yes. We went from 42 to 52 of the 183 medicines with missing lab data.** All ten medicines with a first comparison were tested in other populations. We checked a separate metformin study in people with early memory problems. These comparisons can change which questions we pursue. The missing lab measurements remain missing.

We searched **7,958 additional randomized trials**. The earlier [parallel trial search](../other_trials/README.md) missed studies in which people switched treatments, studies with more than one assignment and even some ordinary trials with the wrong design label. We checked the actual groups, then compared results for the same outcome with and without a single drug.

| Medicines | Earlier comparisons | First comparison here | Total with comparisons |
| --- | ---: | ---: | ---: |
| 183 with missing lab data | 42 | +10 | 52 |
| All 193 | 45 | +10 | 55 |
| 90 on at least one top ten | 21 | +3 | 24 |

28 additional trials provided comparable summaries for 21 medicines. **2 trials involving 2 medicines studied people with Alzheimer’s or related cognitive impairment.** The metformin study reported treatment sequences, so we used the paper separately and kept it outside these counts. We count a medicine once even if several trials studied it. These are counts of available evidence across different populations and outcomes. They cannot establish benefit or guide someone’s treatment.

## What changed for metformin?

**Metformin reached fluid around the brain. We still don’t know if it protects memory.** An [earlier one-year trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC5079271/) in 80 people with early memory loss favored metformin on one recall test. A broader test showed no clear advantage. We looked for another trial with a direct comparison.

All 20 participants in the [second trial](https://clinicaltrials.gov/study/NCT01965756?tab=results) had early impairment or mild dementia attributed to Alzheimer’s. They had no diabetes. They took each treatment for eight weeks. The registry groups people by which treatment came first, so comparing final scores by group would mix the drug and the order. We used the [published analysis, tables 2 and 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC5476214/). It accounts for repeated testing, period and order.

| Measure | Estimated difference with metformin | Approximate 95% interval |
| --- | ---: | ---: |
| Word list learning | +0.31 | −1.17 to +1.79 |
| Word list recall | +0.23 | −0.23 to +0.69 |
| Everyday function, dementia severity rating | −0.38 | −1.94 to +1.19 |
| Time to complete Trails B | −18.26 seconds | −34.89 to −1.64 |

Higher is better for the two word tests. Lower is better for dementia severity and task time. One timed task favored metformin. The team tested many outcomes without correcting for that, so this is a clue to recheck. No clear change in daily function or in spinal fluid amyloid and tau was reported. People switched treatments without a break, which leaves a risk of lingering effects. All 20 completed the trial. It reported no serious events and cannot establish long-term safety. [Interval reconstruction](REPLAY.md)

**What level should the next cell comparison cover?** Eight of ten people in the group given metformin first repeated the fluid collection at week eight. The paper reports fasting averages of 95.6 ng/mL in spinal fluid and 951.9 ng/mL in blood plasma. Using the [parent molecular mass](https://pubchem.ncbi.nlm.nih.gov/compound/metformin), these are about **0.74 and 7.37 µM**. Our [available gene reading](../common_levels/times.csv) used 10 µM. The [other cell screens](../cell_checks/comparison.csv) missed the tau target at 5 µM and the amyloid target at 2 µM. All three were above the observed fluid average. That average is neither an upper limit nor a measurement inside brain cells. We’d want direct measurements around observed human exposure and evidence on memory and daily living over much longer follow-up. The [larger study protocol](https://pubmed.ncbi.nlm.nih.gov/40434891/) describes a way to test this.

## Two other comparisons in people with impairment

* **Varenicline.** In the [six-week comparison](https://clinicaltrials.gov/study/NCT00744978?tab=results) the thinking score differed by −0.42 points (95% interval −1.37 to +0.53, lower is better). [Nausea](https://pubmed.ncbi.nlm.nih.gov/24247022/) was reported more often on drug, 23.3% versus 3.4%. The registry lists serious events in two of 60 on drug and none of 59 on placebo. We’d give this use low priority.
* **Methylphenidate.** [Eleven enrolled](https://clinicaltrials.gov/study/NCT03811847?tab=results). Seven contributed scores during both treatment blocks. A test of thinking averaged 68.8 on drug and 70.7 on placebo, higher is better. This feasibility study did not post enough information for a paired error estimate. Both groups reported no serious events among the seven. The results cannot settle whether treatment helps people function independently.

## What did the models add?

Neither ParticleGAN list gained a comparison. We found new results for three drugs on other lists. The trials studied HIV-related cognitive problems, healthy volunteers and fragile X syndrome. The new medicines were [fluconazole](https://clinicaltrials.gov/study/NCT01354314?tab=results), [doxepin](https://clinicaltrials.gov/study/NCT02353299?tab=results) and [acamprosate](https://clinicaltrials.gov/study/NCT02998151?tab=results). Neither CellGemma cell-based list gained a first comparison. Of 16 retained proposals, midodrine and lorazepam gained first comparisons, both in other populations.

We compared the same [33 saved lists](../../rounds/2026-12-15-products/picks.json), including both ParticleGAN 0.18.1 runs and the rules using measured data in their place. We did not fit to these outcomes. None of the lists gained a first comparison in the target patients. More trial coverage cannot show a model win when lists choose the same medicines or tests measure different things.

[All medicine IDs](medicines.csv) · [Every list](coverage.csv) · [Which lab tests remain?](../active_parent/README.md) · [Plan](PLAN.md)
