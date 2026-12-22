# Did the new ranking find more drugs that preserved daily skills?

**Galantamine rose from third to first, but the search still found only one of two encouraging results in this test.** One run stopped early. With a proposed fix, ParticleGAN also moved valproate from 23rd to third. We’d set it aside. It showed no overall benefit, and about nine more people per 100 stopped because of adverse events.

![The proposed fix put galantamine first, followed by raloxifene, valproate and elenbecestat. Semagacestat stayed out. Resveratrol rose from 27th to 18th, still below the four available places.](../../../docs/rank-transfer.svg)

We used lung and fracture trials to combine 16 scores from drug targets, tissue samples and Google’s CellGemma. In one of the two runs **valproate came first**. In the combined list one drug had a favorable result, two fell short and one lacked a matching test. Across 39 drugs, two had signals, 25 missed and 12 were unclear. Our [earlier CellGemma ranking](FULL_DECODER.md) found both signals but also picked semagacestat.

[The wider search](PREFERENCES.md) kept galantamine third. Voting across proposals traded it for resveratrol and kept three warnings.

## Why we would set three picks aside

| After the search | What changed our decision |
| --- | --- |
| 1. Galantamine | Daily skills declined by [8.16 vs 10.81 points](https://pubmed.ncbi.nlm.nih.gov/24591834/) over two years. This was a secondary measure. The trial stopped early. The [shorter study](https://clinicaltrials.gov/study/NCT00814801?tab=results) was inconclusive. Keep as a test of whether we can recognize a known effect. |
| 2. Raloxifene | A [42-person pilot](https://pmc.ncbi.nlm.nih.gov/articles/PMC4664126/) showed no clear benefit. Two people on treatment and one on placebo had serious events. One died on treatment. Numbers this small cannot establish cause. |
| 3. Valproate | Among those with a final score, daily activity averaged [35.1 vs 41.0](https://pmc.ncbi.nlm.nih.gov/articles/PMC7003728/) at two years. Lower is worse. Only 82 and 76 people contributed. The study found no overall benefit. |
| 4. Elenbecestat | No advantage on daily function. [88 of 1,104 vs 51 of 1,108](https://clinicaltrials.gov/study/NCT02956486?tab=results) left because of adverse events, about three extra per 100. |

**What the registry missed on valproate.** The [trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC7003728/) gives 25 of 153 vs 12 of 160 discontinuations due to adverse events. That is **8.8 more per 100** with an approximate 95% interval from 1.6 to 16.2. Some people returned for assessments after stopping medication. The [registry](https://clinicaltrials.gov/study/NCT00071721?tab=results) does not split exits by reason. We kept these [calculations separate](rank_transfer/followup.csv). “Unclear” refers to the exact two-year test. The unfavorable [unadjusted comparison](RECOVERY.md) and the harms are reasons to reject this pick.

## What the search missed

**Resveratrol** moved up nine places but still ranked 18th. In a [119-person safety trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC4626244/) the daily activity score fell 6.3 vs 9.2 points. The trial was small and the measure secondary. We found no clear memory benefit or second qualifying study here. [Changing the exposure or how the molecule was written](RESVERATROL.md) also changed its rank in a separate test. Seek independent daily function data and serious event counts before pursuing it.

**Semagacestat** stayed out. That avoided a poor choice already excluded by our starting rule. At the lower dose about [14 more people in 100](COMPLETION.md) left for adverse events. The chart flags “events” when the earlier review found an excess of serious events. Stops and exits mean different things.

## Which gaps could we close?

* **Rivastigmine.** The [smaller patch](https://pmc.ncbi.nlm.nih.gov/articles/PMC3199883/#T5) missed the post hoc test at 24 weeks (P = 0.27). The larger patch had a favorable result (P = 0.024), which answers a different dose question. With the smaller patch [38 of 284 vs 21 of 288](https://clinicaltrials.gov/study/NCT00423085?tab=results) left for adverse events.
* **Ladostigil.** A [three-year report in mild cognitive impairment](https://www.clinicaltrialsregister.eu/ctr-search/rest/download/result/attachment/2011-004187-30/1/21335#page=9) resolved the vague registry bound. The daily function comparison missed (P = 0.5007).

These checks reduced the unknowns from 14 to 12. None of the 11 drugs with a second eligible trial passed both tests. Neither the ranking nor these secondary results establish recovery of lost function.

---

The chart shows every new pick and every first-study signal. Start is the initial ranking. Search includes ParticleGAN’s proposals. A signal means one favorable comparison. A miss means it fell short of the statistical screen. None of these ranks is a treatment recommendation.

[How we tested the search](RANK_TRANSFER_METHODS.md) · [Every trial and warning](rank_transfer/trials.csv) · [New sources](rank_transfer/additional_sources.csv) · [All scores](rank_transfer/scores.csv)
