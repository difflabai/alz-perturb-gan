# Would resveratrol help people keep doing daily tasks?

**Check the original records before proposing a new trial.** In one 52-week US study, both groups declined. The resveratrol group lost 2.90 fewer points on a 78-point scale. A longitudinal analysis favored treatment. The simpler comparison is compatible with either harm or benefit. We also found a larger and more precise difference in diarrhea than the broad digestive category suggests. No result here establishes a reason to take a supplement.

[Trial record](https://clinicaltrials.gov/study/NCT01504854?tab=results) · [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4626244/) · [Plan](PLAN.md) · [All medicines](../../README.md)

## What would a patient have experienced?

![Resveratrol vs placebo among 64 and 55 people. Diarrhea affected 26 vs 7, weight decrease 11 vs 0 and serious events 13 vs 10. Symptoms overlap.](symptoms.svg)

[Figure 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4626244/#F1) · [Table 2 and footnotes](https://pmc.ncbi.nlm.nih.gov/articles/PMC4626244/#T2) · [People and risk differences](symptom_counts.csv) · [Eight other registry terms](resveratrol.csv)

* **Diarrhea.** The [registry](https://clinicaltrials.gov/study/NCT01504854?tab=results) and Table 2 agree on 26/64 vs 7/55 people, or 40.6% vs 12.7%. The excess is **27.90 per 100**, 95% interval +12.02 to +41.71. The two-sided Fisher P is 0.00089. Adjusting for 28 serious and eight other terms in this pair gives 0.032. Adjusting across [the whole search](README.md) gives 1. We had already seen this result. The interval is unadjusted and this comparison is exploratory.
* **Why the summary differs.** The broader digestive category is 27/64 vs 18/55, a difference of +9.46 per 100 (−7.90 to +25.83), Fisher P = 0.345. The [text](https://escholarship.org/content/qt00p1c7db/qt00p1c7db.pdf#page=5) associates those percentages with nausea and diarrhea. Yet only 7 placebo recipients had diarrhea and 5 had nausea. Even with no overlap, at most 12 had either. If these symptoms are included in the category, **at least six** of the 18 had neither. In the treatment arm, at least 13 of the 27 had both. [Bounds from the counts](digestive.csv) assume the same people, time window and coding. The exact overlap is unknown.
* **Weight.** The paper lists weight decrease in 11/64 vs 0/55, +17.19 per 100 (+7.39 to +28.21). Mean weight changed by −0.92 kg vs +0.54 kg. The paper’s symptom label gives no individual threshold for how much weight was lost. Neither nausea nor weight decrease appears in the eight other registry terms despite the 5% threshold. The paper also reports fewer people with back pain and joint pain on treatment. We did not insert these paper-only findings into the registry tests.
* **Serious events and stopping.** Any serious event affected 13/64 vs 10/55, +2.13 per 100 (−12.44 to +16.06). One vs two people died. The investigators judged the deaths unrelated. Eleven vs seven stopped treatment early, three vs four because of adverse events. Eight vs seven left the study early, one vs two because of adverse events. A person may stop treatment and stay under observation. The stopping counts cannot be combined.
* **Which total to trust?** The reported 355 vs 302 adverse events agree across the paper and primary registry outcome. The registry shows 56 vs 48 analyzed for that outcome despite labeling it intention to treat. The adverse-event table uses 64 vs 55 at risk, with 64 vs 52 affected by other events. That makes 116 people, exceeding the paper’s 113 people with **any** event. Both totals cannot describe the same definition and population. The [raw counts by term](terms.csv) and [arm totals](arms.csv) preserve what was posted. Coding, observation time and revisions need reconciliation. These discrepancies do not establish misconduct.

## What is the size of the function signal?

The caregiver-rated ADCS-ADL covers activities such as dressing, shopping and keeping appointments. Lower scores mean greater impairment. In this study of mild to moderate Alzheimer’s disease it was [secondary in the original registration](https://web.archive.org/web/20210306061158/https://www.clinicaltrials.gov/ct2/show/record/NCT01504854). We cannot translate a mean difference into a number of people who retained independence.

| [Reported measurements](visits.tsv) | Resveratrol | Placebo |
|---|---:|---:|
| Randomized | 64 | 55 |
| Mean age in years | 69.8 | 73.0 |
| Mean years since symptom onset | 3.9 | 5.5 |
| Entry score, mean (SD) | 63.7 (10.8) | 60.5 (10.7) |
| Week 52 score, mean (SD) | 57.4 (12.3) | 51.3 (14.5) |
| Change, mean (SD), using the paper for direction | −6.3 (11.6) | −9.2 (12.6) |
| In the registry change row and completed in Figure 1 | 56 | 48 |

A final score difference of **6.1** includes a **3.2** point advantage at entry. The [unadjusted change contrast](../resveratrol.csv) uses the reported change SDs, positive registry magnitudes with signs from the paper and the 56 and 48 denominators. It gives **+2.90** with a normal 95% interval of **−1.78 to +7.58**. Welch’s two-sided test gives P = 0.228. Both calculations treat the registry values as summaries of observed individual changes. Matching counts alone cannot verify this interpretation.

The [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4626244/) gives P = 0.03 using repeated visits, including people with at least one follow-up. The model allowed for baseline outcome, age, assignment, visit, treatment by visit and selected additional covariates. It assumed first-order autoregressive correlation. The authors report a post hoc adjustment for symptom duration did not change the functional result. A post hoc low baseline spinal fluid amyloid subgroup had P = 0.055 for daily function in 88 people. The trial tested several outcomes without a multiplicity correction. It found no clear advantage on the main cognitive measures. Brain volume decreased more in the treatment group, with uncertain clinical meaning.

A repeated-measures analysis can gain precision from baseline and earlier visits. It can also depend on who returned, which covariates were used and how missing outcomes were handled. Neither aggregate calculation can reproduce or invalidate the reported model.

## How sensitive is the decision to missing data?

Our [research margins](../../PLAN.md) are 2.34 points (3% of the full scale) or 2.15 points (0.2 pooled baseline SD). They are screening choices. Patients did not define them. The observed contrast exceeds both, but its interval includes zero.

For a **hypothetical analysis with every change observable**, let T and C denote extra mean points of decline among the missing, relative to those observed in the same arm. Positive values mean worse outcomes. The gap becomes `2.90 − (8/64)T + (7/55)C`. This uses the exact proportions missing. It cannot describe what happened after death.

| Boundary | Extra decline in missing treated people, controls unchanged | Less decline in missing controls, treated unchanged | Equal shifts in opposite directions, each group |
|---|---:|---:|---:|
| 2.34 points | 4.48 | 4.40 | 2.22 |
| 2.15 points | 5.99 | 5.89 | 2.97 |
| Zero | 23.20 | 22.79 | 11.50 |

A modest imbalance could bring the point estimate below our screening margin. It would take a much larger imbalance to erase it. If both groups with missing scores declined five points more, the contrast would be +2.91. If only missing treated people declined five points more, it would be +2.275. These are arithmetic scenarios. They do not estimate how the missing people fared. [Tipping points](tipping.csv) · [Fixed scenarios](absent.csv)

### What if death prevents assessment?

The public flow counts do not identify which deaths preceded the last assessment. Suppose the one treated and two placebo deaths were all among those missing by week 52. That leaves seven and five missing survivors. Two different questions are possible.

* **Scores among survivors.** Allow the unobserved survivors to have any final score from 0 to 78. The difference in final means can range from −2.80 to +13.23. The starting scores among survivors are unknown. Survival can itself depend on treatment, so this comparison cannot isolate a causal effect.
* **A combined outcome.** As a separate sensitivity test, assign death the same value as the lowest possible state in a combined survival and function measure. This value judgment produces a different outcome from the observed daily function scores. With missing survivors at the observed final mean of their arm, the difference in changes is +3.87. The possible range is −4.84 to +10.79 if missing survivor means can take either extreme.

These [conditional ranges](death.csv) do not incorporate sampling uncertainty. Death dates, early termination scores and follow-up after stopping treatment are needed.

## Can we reconstruct an adjusted result from the tables?

Only under additional assumptions. For the same people measured twice, `cov(start, end) = (variance(start) + variance(end) − variance(change)) / 2`. The [baseline table](https://pmc.ncbi.nlm.nih.gov/articles/PMC4626244/#T1) covers 64 and 55. The change row covers 56 and 48. Missing baseline information within the latter groups matters even if the displayed means agree exactly.

To see why, suppose the final and change summaries used exactly the same people and their entry means equaled the full-arm entry means. Fit a **hypothetical** final-score regression on assignment and starting score from the resulting moments. Assume one slope, equal residual variance and independent people. These are examples of the summary information needed, separate from the paper’s longitudinal model.

| Assumption about entry SD | Implied entry SD among those assessed, treated vs control | Adjusted difference in this scenario (95% t interval) |
|---|---|---|
| Assessed groups have the full-arm SDs | 10.80 vs 10.70 | +4.05 (−0.49 to +8.58) |
| All missing within each arm start at its mean | 11.56 vs 11.47 | +4.11 (−0.36 to +8.57) |
| Missing participants have SD 15 in each arm | 10.25 vs 10.14 | +4.00 (−0.59 to +8.58) |
| Missing participants have SD 25 in each arm | 7.35 vs 7.19 | +3.51 (−1.30 to +8.33) |

With equal starting means for those observed and missing within each arm, their sums of squared deviations must add to the reported total. Varying just one unknown component gives different answers consistent with that constraint. The [calculation](../../resveratrol_check.py) checks the scale limit for the missing group’s variance and the covariance inequality. It uses rounded moments. [Independent matrix calculations](../../independent_adverse.py) recovered the [same four scenarios](conditional.csv). None is an estimate from the trial records.

## Can a different product resolve the uncertainty?

**Exposure.** The US trial used a specified product and escalated from 500 mg daily to 2 g daily. [Table e-1](https://pmc-oa-opendata.s3.amazonaws.com/PMC4626244.1/supp_WNL.0000000000002035_Tables.pdf#page=1) reports week 52 parent resveratrol in spinal fluid of 0.45 ng/mL, SE 0.14. At 228.247 g/mol this is **1.97 nM**, SE 0.61. The [earlier neuron comparison](../../../current_v17/SYNAPSE.md) used 12.5 µM nominally, about [6,340 times higher](exposure.csv). Neither concentration measures unbound drug at a human synapse. The [metabolites differ](../../../current_v17/RESVERATROL.md). A [supplement label](../PRODUCTS.md) does not demonstrate matching exposure or benefit.

**Trans-resveratrol.** A [30-person study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8571425/) reported a 5.5-point difference in declines and a 5.9-point difference at the final visit. The assigned daily amount was 500 mg. If all 15 people in each arm contributed, a simple final-visit comparison gives −2.52 to +14.32 around the latter difference, Welch P = 0.180. The reported P = 0.06 may reflect a different analysis. Weight loss affected 6 vs 3, diarrhea 6 vs 5. The design, comparison and denominators need confirmation. We cannot assume equivalence to the US product.

**Combination with glucose and malate.** The [registration](https://clinicaltrials.gov/study/NCT00678431) lists actual enrollment of 27, with cognition as the primary outcome. The [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6240843/) reports 32 randomized and 29 contributing data. The reported yearly changes are −0.75 vs −5.58, while the treatment-by-visit coefficient is 0.419 (−0.543 to +1.382). Different participants can contribute at different visits. Subtracting two group means need not recover the average paired change.

The paper reports seven events in three treated people and 29 in four controls. [Table 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC6240843/#tbl4) lists eight treated psychiatric events alone. Its ten rows sum to 21 and 29, respectively. Events can have more than one code. Even without summing across systems the largest treatment entry exceeds the text total. Verify definitions and transcription before using these numbers. [Transcribed cells](rgm_events.tsv) · [Arithmetic](episodes.csv)

## What evidence could change the decision?

The [ADCS data catalog](https://www.adcs.org/data-sharing/) lists **ADC-037** for application, review and a data use agreement. No request was submitted. Availability of each field still needs confirmation. Before examining individual records, specify the following analysis.

1. **Recover the analysis population.** Account for all 119 assignments, the first post-baseline visit, visits after stopping treatment, early termination, timing of deaths and the 104 final observations. Obtain the scoring key, visit dates, reasons for missingness, outcome definitions, analysis plan and protocol versions. Confirm whether change values are individual changes.
2. **Reproduce the original analysis.** Identify which covariates entered each model and the specific contrast behind P = 0.03. Report effect sizes, uncertainty, sample sizes by visit and the complete set of clinical outcomes tested. Preserve the original analysis separately from any new choices.
3. **Check robustness.** Estimate week 52 function by assignment, keeping observations after discontinuation. Fix baseline score, age and symptom duration in advance. Compare the original covariance structure with a less restrictive one. Examine departures from the missing-data assumptions, survival and combined outcomes separately. Report memory, weight, gastrointestinal events, serious harms and imaging even if unfavorable.
4. **Check tolerability and exposure.** Reconcile participant-level symptom codes, onset dates, recurrence, dose reductions, weight and discontinuation. Compare concentrations by formulation, dosing time and adherence if these measurements exist. Do not select only people able to tolerate the highest exposure to estimate a benefit.
5. **Decide.** Only reconsider an independent trial if the functional effect remains credible at a reproducible, tolerated exposure and the safety questions are resolved. Require a prespecified primary measure of daily function, independent confirmation and tolerable harms before advancing a new use. Greater decline, an effect driven by selective follow-up, or harms outweighing credible benefit would end this line of work.
