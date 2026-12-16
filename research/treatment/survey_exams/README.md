# Did either group remember more words?

[**Follow-up** · The memory lead weakened when we followed people over time.](../daily_function/README.md)

**People taking pantoprazole recalled 1.4 more words out of ten than people taking omeprazole.** We’d check this in data that follow people over time. We have no evidence here that starting either medicine preserves memory. Both reduce [stomach acid](https://medlineplus.gov/ency/patientinstructions/000381.htm).

| Check | Difference in words, pantoprazole minus omeprazole |
| --- | ---: |
| After adjustment, 62 vs 310 people | +1.40 (95% interval +0.63 to +2.17) |
| 2011–12 alone | +0.76 (−0.14 to +1.66) |
| 2013–14 alone | +1.56 (+0.39 to +2.72) |
| At least a year of reported use | +1.44 |
| Leave out one sampling cluster at a time | +1.16 to +1.58 |
| Give each person the same starting weight | +1.05 |

This was one of 22 planned comparisons (adjusted p = 0.019). The periods are parts of the same survey and the earlier interval spans zero. The unadjusted gap was +1.86. The first comparison we picked in advance, metoprolol versus atenolol, was inconclusive at +0.13 words (−0.39 to +0.65).

Fewer than ten pantoprazole users reported limitations due to confusion or trouble remembering. We don’t know the groups’ memory scores before treatment or the reason for each prescription. A [longitudinal analysis in older adults](https://pmc.ncbi.nlm.nih.gov/articles/PMC10527011/) grouped these medicines together and found no clear link to cognitive decline or dementia. It didn’t directly compare these two medicines. We need to compare changes from similar starting scores, including everyday function, side effects and discontinuation.

**How we found it.** The survey comparison raised this question. In our [original rankings](../repurpose/rankings.csv) pantoprazole ranked 80th and 34th out of 172 listed drugs in the two ParticleGAN runs. CellGemma’s drug score placed it 152nd. Our [separate cell tests](../cell_checks/lookup.csv) used levels above our blood estimate and gave no supporting hit. No lab verdict changed.

[See the differences and intervals](https://difflabai.github.io/alz-perturb-gan/exams.html) · [All results](results.csv) · [Plan](PLAN.md) · [Data checks and replay](REPLAY.md)

## How many questions could we answer?

US adults aged 60 or older, 2011–14. They practiced a list of ten words three times and tried to recall them later. We compared people who reported using one of two medicines for at least six months. We gave more weight to people with similar measured health and backgrounds.

| What we had | Count |
| --- | ---: |
| Pairs of medicines chosen before comparing exam results | 22 |
| At least 50 current users in each group | 11 |
| Enough comparable exams | 9 |
| Unresolved medicines included in those comparisons | 10 of 183 |
| Of those, no comparison in our earlier trial search | 4 |
| Of those, also no separate cell test | 0 |
| On the list for two new gene measurements and in a usable comparison | 1 |

The first ParticleGAN top ten in the product screen had no medicine in a usable comparison. The repeat run had 0. [Coverage for every ranking](coverage.csv) tells us which predictions could be studied in these exams. These groups share people. They cannot score a model trained to predict changes in gene activity.

**What’s missing?** We have one exam per person. We lack a before-and-after comparison, complete prescription reasons and dose, and a reliable measure of who stopped a drug because of harm. Check whether people with similar memory scores at the start decline at different rates. This result gives no reason to take or switch either medicine for Alzheimer’s. These observations give no reason to change medication.

[Look up a medicine](medicines.csv) · [Count users](pairs.csv) · [See the groups we left out](details.csv) · [Check the survey sources](sources.csv)
