# What did the extra trials tell us about memory?

**We still have trial comparisons for 52 of 183 medicines missing lab data.** Six more had narrower results, such as one item on daily activities in a trial for another condition. We also recovered a better way to check the metformin result in people with memory problems.

Before people switched treatments, the metformin group recalled 15.10 words on average and the placebo group recalled 14.67. The difference is too uncertain to establish a memory benefit. [See the trial](https://clinicaltrials.gov/study/NCT01965756?tab=results).

![Metformin vs placebo. Words recalled at eight weeks. The 95% confidence interval includes no difference.](../../../docs/recovered.svg)

In a separate trial of nilotinib, people in both groups lost daily skills. The decline looked smaller with the drug, but the estimate is uncertain, the reports disagree on counts and the participants had Lewy body dementia.

[Find a medicine](https://difflabai.github.io/alz-perturb-gan/trials.html#find) · [Check the intervals](intervals.csv) · [Download the comparisons](studies.csv)

## Did metformin help memory?

**The result is still uncertain.** In the [20-person trial](https://clinicaltrials.gov/study/NCT01965756?tab=results) the starting scores were 14.35 and 14.70 out of 30, across three attempts to recall a list of ten words. At eight weeks the difference was 0.43 words. The range above is an unadjusted comparison before the groups switched. The [earlier review](../paired_trials/README.md) describes the investigators’ paired analysis. The same 20 people supplied both results.

* On a timed task the groups took 164 and 170.86 seconds. The difference of −6.86 seconds has an approximate range of −93.38 to +79.66. They started 22 seconds apart. A faster final time alone is weak evidence.
* A [second study](https://clinicaltrials.gov/study/NCT02986659?tab=results) enrolled 30 people with mild cognitive impairment and coronary disease. At week 12 the posted changes in a thinking test were −0.091 and +0.91 points, with 11 and 12 measurements. The difference of −1.00 has a range of −2.49 to +0.49. We kept the studies and scales separate.

## Nilotinib needs a closer look at the counts

[We found the drug in spinal fluid](../human_observations/README.md). The additional [six-month trial](https://clinicaltrials.gov/study/NCT04002674?tab=results) enrolled 43 people with **Lewy body dementia**. It cannot tell us that nilotinib helps people with Alzheimer’s. Safety was the main question. The drug carries a [boxed warning about heart rhythm and sudden death](https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid=6093952a-5248-45cb-ad17-33716a411146).

* Both groups lost daily skills. They started at 72 versus 65.72 points and declined by 1.22 versus 4.47. The difference of 3.25 points has an approximate range from −0.91 to +7.41. All four reported differences in thinking and function point in the same direction. **All four ranges include no difference.** These measures came from the same small group.
* The [paper](https://www.mdpi.com/2077-0383/14/12/4245) describes 18 per arm completing procedures. The registry lists 19 and 18 completing, while three outcome tables use 18 and 19. We used the posted change rows with their own counts as a sensitivity check. The endpoint means do not always reconstruct those changes. We kept the results out of the main count.
* **Six versus 21 falls does not mean 15 fewer people fell.** The nonserious event table shows 4 of 21 versus 6 of 22 people with falls. The difference of −8.2 people per 100 has a range from −32.0 to +17.0. One fall in the drug group is listed separately as serious. The same person can appear in both tables. Two people in each group experienced serious events, and neither group reported a death.

## What did the six narrower results add?

Celecoxib, dexamethasone, diclofenac, sorafenib, tamoxifen and zolmitriptan had a first, less comparable result among the medicines missing lab data. For example, [returning to activity within 20 minutes of cluster headache treatment](https://clinicaltrials.gov/study/NCT04066023?tab=results) gives us no evidence about preserving independence over months or years.

## Can we tell which search worked better?

**No.** Looking inside tables added observations. Both full ParticleGAN searches gained as many comparisons as the same searches using measured cell data in place of generated data. A count measures how much we can check, even when a result goes against the drug.

| Medicines with a comparison in people, any condition | [Earlier](../paired_trials/README.md) | After checking tables | Including narrower results |
|---|---:|---:|---:|
| All 193 | 55 | 55 | 63 |
| 183 missing lab data | 52 | 52 | 58 |
| ParticleGAN · first ten | 1 | 1 | 3 |
| Measured version · first ten | 1 | 1 | 3 |
| ParticleGAN · repeat ten | 3 | 3 | 3 |
| Measured version · repeat ten | 3 | 3 | 3 |

We checked 170 treatment comparisons across 162 outcomes in 89 trials. We retained 74 medicine and trial combinations from 74 trials, including separate results for narrower questions. Of these trials, 35 contributed a medicine comparison missing from the earlier trial list. **No medicine got its first comparison in the disease we are targeting.** Reusing a trial adds no new participants.

The main count requires a separate result for a relevant test. The last column also allows narrower results such as single questionnaire items and groups that might include children. Neither count includes safety reports alone. Neither tells us how many medicines helped. These results leave the original lab decisions unchanged.

[Check all 33 lists](coverage.csv) · [All medicines](medicines.csv) · [How to reproduce this](REPLAY.md) · [Back to the treatment question](../../../README.md)
