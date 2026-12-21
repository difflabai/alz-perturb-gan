# Did we overlook useful Alzheimer’s trial results?

**Yes. Two trials of other drugs also tested donepezil.** We went back through all 78 studies in our daily-skills search. Both donepezil comparisons suggested less loss of everyday skills at 24 weeks. Both were too uncertain to settle the question alone. Our model estimated less than one point of benefit in each. The trials reported about 3½.

**Did ParticleGAN help us choose?** Among six drugs, our two-position ParticleGAN and CellGemma search picked rosiglitazone. Measured tissue picked galantamine. Donepezil came third with ParticleGAN. It would have come first just by sorting the names. Within three existing memory medicines, all three tissue methods picked galantamine. None of this establishes which treatment works best.

![Donepezil at 24 weeks. We predicted 0.68 and 0.60 points above placebo. The studies reported 3.6 and 3.4 points. Both 95% intervals include zero.](../../../docs/dad.svg)

**What we would follow up.** Use donepezil, galantamine and the rivastigmine patch as tests a new search should be able to recognize. Look for a benefit in the same people on a daily activity scale and in the help they actually need. Check whether they can tolerate the treatment long enough to benefit. We found no new use or reason to change treatment. These three medicines already appear in [NICE guidance for mild to moderate Alzheimer’s](https://www.nice.org.uk/guidance/NG97/chapter/recommendations). The results concern people with symptoms. They cannot show prevention or repair.

## How much difference did people see?

Caregivers answered questions about activities such as dressing and handling money. The Disability Assessment for Dementia (DAD) runs from 0 to 100. **A positive difference favors treatment over placebo on average.** It does not tell us how long a person could stay independent. Trial duration, participants and treatment schedules differ. Read each row against its own control.

| Treatment and trial | Follow-up | DAD points above placebo | What makes the result uncertain? |
|---|---|---:|---|
| Donepezil in [the rosiglitazone study](https://clinicaltrials.gov/study/NCT00428090?tab=results) | 24 weeks | +3.6 (−0.4 to +7.5) | 55 vs 129 had data at the visit. More people left the donepezil arm. |
| Donepezil in [the SAM-531 study](https://clinicaltrials.gov/study/NCT00895895?tab=results) | 24 weeks | +3.4 (−0.1 to +6.9) | The adjusted change differs from comparing the end scores. Doses could vary. |
| Galantamine in [the two-year study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3937252/) | 24 months | +2.65 (+0.93 to +4.37) | The study closed early. Earlier scores filled in for missing visits. |
| Galantamine in [the Japan study](https://clinicaltrials.gov/study/NCT00814801?tab=results) | 24 weeks | +1.8 (−0.2 to +3.7) and +0.5 (−1.5 to +2.4) | The upper strength did better on the thinking test. Both daily skill results are inconclusive. |
| Rivastigmine in [the patch trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC3199883/#T5) | 24 weeks | +1.17 (−0.77 to +3.11) and +2.28 (+0.31 to +4.25) | The larger patch did better on this part of a broader test. The primary overall assessment was inconclusive. |

Each row with two strengths lists the smaller one first. Intervals are 95%. We calculated unadjusted intervals for the two-year and patch trials from the reported change scores, standard deviations and counts. For the other three, we used the trial’s adjusted comparisons. The two strengths in a study share one placebo group. Differences between estimates do not show that one strength beat the other. [All arm values, adjusted estimates and sources](dad/pairs.csv) · [Our interval calculations](dad/function.csv)

## Did donepezil hold up in both studies?

**The results agree on direction.** They were additional arms in trials designed to study other treatments. Combining these two adjusted estimates gives **+3.49 points** (approximate 95% interval +0.87 to +6.11) if both studies estimate the same effect. With a two-point standard deviation in true effects across studies the interval widens to −0.33 to +7.32. Dropping either study leaves an inconclusive result. This is a check of two recovered comparisons. The [broader evidence review](https://www.cochrane.org/evidence/CD001190_donepezil-people-dementia-due-alzheimers-disease) covers many more trials.

* In the first study the change was −0.2 versus −3.7. We used the authors’ adjusted difference of 3.6. **28 of 83** assigned donepezil and **34 of 165** assigned placebo did not finish. That is 13 more per 100 on donepezil (about 2 to 25 more). Adverse events accounted for 11 vs 10 departures. Six vs ten people experienced a serious event.
* In the second, the reported means were 73.2 and 77.4 at the start, then 75.6 and 76.7. Subtracting the end scores alone would give −1.1. We used the adjusted change of +3.4 at 24 weeks, before the placebo group switched treatments. The analysis included 102 vs 97. Of 106 vs 107 starting the period, 20 vs 21 did not complete it. Serious events affected 4 of 104 vs 7 of 106 people in the safety groups. One departure in the donepezil arm was recorded as a death. Full mortality totals were unavailable.
* The first study increased donepezil after four weeks. The second allowed an increase from week seven. We used one comparison per trial, with weights calculated from the width of each reported interval. The selected subset and imprecise estimates matter more than the second decimal place. [Arms and estimates](dad/pairs.csv) · [Vary the pooling assumption](dad/pool.csv)

## What did we miss about galantamine?

**The first report missed a primary outcome.** We checked for deaths in the safety tables. The [two-year registry record](https://clinicaltrials.gov/study/NCT00679627?tab=results) lists them separately. It reported that **33 of 1,024** people on galantamine and **56 of 1,021** on placebo died. The trial reported a hazard ratio of 0.58 (95% interval 0.37 to 0.89). The 29 vs 41 deaths listed as reasons for leaving were incomplete for this purpose. An independent board recommended ending the study early. This one result does not establish a survival benefit elsewhere.

**Were people more independent?** Average DAD scores fell 8.16 points on galantamine and 10.81 on placebo. The MMSE thinking score declined 1.41 vs 2.14 points out of 30. But caregivers still provided care on 6.20 vs 6.13 days in the past week, up from 5.77 vs 5.91. Six vs five people were recorded as living in an institution at month 24. These sparse numbers give no clear evidence of needing fewer days of care. Days say nothing about hours each day. [Care results](dad/care.csv)

**What if missing observations mattered?** Only 661 of 2,045 people who started treatment finished. Another 830 stopped because the trial closed and 554 left for other reasons. The analysis carried forward the last observation for both scores. The registry gives 906 per group. [Figure 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC3937252/#f4-ndt-10-391) shows 810 vs 822 at 24 months after carrying scores forward and notes two excluded sites. That includes people who left before month 24. The approximate interval is +1.01 to +4.29 using registry counts and +0.93 to +4.37 using the figure. We cannot tell why the analysis counts differ from aggregate data alone.

As a stress test, assume that every noncompleter on galantamine would have lost about four more DAD points than represented in the analysis and that placebo scores were accurate. This would erase the observed advantage. Completion is a proxy for missing measurements. This exercise cannot correct missing data or assign outcomes after death. [Sensitivity calculations](dad/missing.csv) · [What the original check measured](RECOVERY.md)

**Tolerability matters.** Nausea was reported in 85 vs 24 people, about six more per 100 on galantamine. Serious events affected 129 vs 123 and 53 vs 43 left due to an adverse event. In Japan, nausea occurred in 24 of 192 and 32 of 194 on the two strengths versus 11 of 194 on placebo. Weight decrease was reported in 12, 10 and 5 respectively. Death totals remain missing for that trial. Our results concern Alzheimer’s disease. The [systematic review](https://www.cochrane.org/evidence/CD001747_does-galantamine-help-people-dementia-due-alzheimers-disease-and-people-mild-cognitive-impairment) separates mild cognitive impairment and reports a small average functional benefit in Alzheimer’s.

## What did the patch trial add?

Our original search checked only the smaller patch for daily skills. The [study report](https://pmc.ncbi.nlm.nih.gov/articles/PMC3199883/#T5) also tested a larger patch. With that patch, people lost 1.88 DAD points in 24 weeks, versus 4.16 with placebo (P = 0.024). The thinking score favored the patch (P = 0.005). The overall clinical assessment with caregiver input did not clear its primary test (P = 0.067). These scores used the last available observation. The DAD result is one of several parts of the assessment.

Adverse events led **34 of 287** people assigned the larger patch and **21 of 288** assigned placebo to stop. Nausea affected 20 of 287 vs 9 of 286 in the safety groups. Serious events affected 18 of 287 vs 20 of 286. The registry recorded one death as a reason for leaving placebo and none as a reason for leaving the larger patch arm. It did not supply a total death count in the safety table.

Across these comparisons no treated group crossed our review flag of two additional serious events per hundred. Several intervals allow that difference or more. We checked reported falls, fainting, fractures and weight changes without adding overlapping event categories. Empty cells mean unavailable. [Group counts](dad/safety.csv) · [Events](dad/events.csv) · [Risk differences and 95% intervals](dad/risks.csv) · [How the models performed](DAD_METHODS.md)
