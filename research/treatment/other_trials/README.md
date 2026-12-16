# What did the wider search tell us about Alzheimer’s?

**We found 22 more medicines with a comparison involving memory, thinking or daily function. None of those comparisons established a treatment for Alzheimer’s.** The most useful result was a reason to lower the priority of valproate. Metformin remains an open question.

We read the titles of the measurements in 40,812 randomized trials with published results across all conditions. We checked the groups to see whether an existing medicine was the only treatment assigned differently. We counted comparisons in **any** population, including relevant side effects. The lab results stay unchanged. No new comparison here is a reason to start or stop a medicine.

| Medicines | Earlier search | First comparison here | Either search |
| --- | ---: | ---: | ---: |
| 183 with missing lab data | 20 | +22 | 42 |
| All 193 | 21 | +24 | 45 |

[Find a medicine and see who was studied](https://difflabai.github.io/alz-perturb-gan/trials.html) · [Earlier results](../direct_trials/README.md) · [Plan](PLAN.md) · [Audit and replay](REPLAY.md)

## Which results matter most?

**Deprioritize valproate.** We linked divalproex to the active drug in a [24-month trial](https://clinicaltrials.gov/study/NCT00071721?tab=results) of 313 people with moderate Alzheimer’s. It did not delay agitation or psychosis, the main question. It also did not slow loss of thinking or everyday function. Sleepiness and trouble walking were more common. Only 122 completed two years while still on study medication. The aggregate numbers with serious events, 51/153 versus 62/160, miss important differences in tolerability. [Full analysis](https://pubmed.ncbi.nlm.nih.gov/21810649/)

**Keep metformin on the research list.** The [small earlier trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC5079271/) in people with early memory problems favored metformin on one recall measure. A broader test did not clearly improve. Here is what the extra comparisons add.

* In [114 older adults with obesity and frailty](https://clinicaltrials.gov/study/NCT04221750?tab=results), it is easy to credit the wrong intervention. The larger difference of +2.9 points (95% interval +0.6 to +5.1) compares groups that **both got metformin**. They received different lifestyle programs. For the two groups with the same exercise and diet program, 38 per group, adding metformin gave a six-month difference of +1.1 points (−1.3 to +3.5) on a thinking test. The main physical performance measure also showed no clear advantage. Serious events affected 4 versus 6 people, and 0 versus 2 deaths were reported. This small trial cannot settle harms or Alzheimer’s benefit. [Paper](https://pubmed.ncbi.nlm.nih.gov/42532077/)
* In [40 older adults with insulin resistance](https://clinicaltrials.gov/study/NCT03733132?tab=results) the ten-month changes were +2.90 versus +1.45. Again the difference was unclear (p = 0.389). [Paper](https://pubmed.ncbi.nlm.nih.gov/40964018/)
* The [third trial](https://clinicaltrials.gov/study/NCT03593538?tab=results) measured thinking after a day without smoking in people with HIV. This short-term endpoint cannot tell us about Alzheimer’s progression.
* The [Diabetes Prevention Program follow-up](https://clinicaltrials.gov/study/NCT00038727?tab=results) belongs in a separate column. Treatment use overlapped after the randomized phase. Year-eight totals for recall were 36.24 versus 36.41, and for speed of processing 48.99 versus 49.83 by original assignment. [Early report](https://pubmed.ncbi.nlm.nih.gov/28500216/). A [later preprint](https://www.medrxiv.org/content/10.64898/2026.08.05.26359234v2.full) reported fewer dementia diagnoses relative to normal cognition in an adjusted comparison (odds ratio 0.40, 95% interval 0.17–0.97). The unadjusted comparison was uncertain (0.55, 0.24–1.23), as was the overall comparison across diagnostic categories. Only 1,483 of the original 3,234 were assessed. Few cases, multiple tests and selection limit that finding. It cannot establish prevention.

The next informative result would compare memory and everyday function over time in the intended population. Check [the larger memory trial](https://clinicaltrials.gov/study/NCT04098666) for results and treatment discontinuation.

**Lower the priority of pioglitazone for memory.** In [IRIS](https://clinicaltrials.gov/study/NCT00091949?tab=results), 1,699 people per group contributed to a global thinking test after stroke or transient ischemic attack. Baseline scores were high, median 97/100. The estimated difference over five years was −0.023 points (95% interval −0.326 to +0.280). The [same study](https://pubmed.ncbi.nlm.nih.gov/26886418/) found fewer strokes or heart attacks combined but more fractures requiring surgery or hospital care, 99/1,939 versus 62/1,937. This is one study, with potential for ceiling effects. A separate small study in mild cognitive impairment did not show improved cognition either. [IRIS cognition](https://pubmed.ncbi.nlm.nih.gov/28939682/) · [Fractures](https://pubmed.ncbi.nlm.nih.gov/27935736/) · [Mild impairment](https://pubmed.ncbi.nlm.nih.gov/25852732/)

## Which leads remain weak?

**Nimodipine** was added to galantamine in [mixed dementia](https://clinicaltrials.gov/study/NCT00814658?tab=results). Only five versus eight people contributed to one 24-week thinking test. The groups started at different levels. [No clear evidence of better cognition or quality of life](https://pubmed.ncbi.nlm.nih.gov/24964105/). **Sirolimus** was tested in [older adults](https://clinicaltrials.gov/study/NCT02874924?tab=results) for eight weeks, with 14 per group for the executive function measure. That comparison cannot answer whether the drug preserves memory in Alzheimer’s.

## Did this help compare predictions?

Seven of 39 proposed follow-ups had additional comparisons, four for the first time. The first full-length ParticleGAN top ten gained none. The repeat gained **raltegravir**, a study of [three people per group with HIV](https://clinicaltrials.gov/study/NCT01448486?tab=results). The measured and generated cell lists from CellGemma gained comparisons for three and two medicines respectively. The populations and outcomes differ. Using coverage as a win would favor medicines that happened to be studied.

These are the [previously saved lists](../../rounds/2026-12-15-products/picks.json). We did not retrain the models on patient data. Neither the comparisons nor the safety terms count toward a lab pass. [All 33 lists](coverage.csv) · [Medicine and trial IDs](medicines.csv)

## What did we miss?

Of the 40 earlier comparisons, the simpler name search found 39, adding aliases found 39 and checking treatment groups found 40. Requiring a posted title on our list left 33. We retained all earlier comparisons. Search terms can miss code names, measures embedded in text and studies with different designs. Public trial data can be incomplete. [Known comparisons](known.csv)

* The new title review covered [263 links](review.csv) between 70 medicines and 205 trials with 437 matching titles. We could isolate one ingredient for 72 links in 72 trials, covering 35 medicines. 19 medicines had at least one primary measure. 32 of the 35 still lack lab data. Some medicines had different studies in the earlier search. We counted two additional rows from one long-term follow-up separately.
* For serious events we reviewed [49 links](event_review.csv) for 31 medicines in 43 large masked trials. In 31 trials, covering 19 medicines, we could identify the right groups. Only 11 trials covering 8 medicines had a relevant term with explicit counts in both groups. [All groups including absent terms](event_pairs.csv)

The same people can appear under several outcomes, arms or terms. We never added them across rows. Selection was frozen before the new downloads. The reviews and checks for errors came afterwards. This exploratory work may contain errors and misses. [ClinicalTrials.gov terms](https://clinicaltrials.gov/terms-conditions) · [Source checks and limitations](REPLAY.md)
