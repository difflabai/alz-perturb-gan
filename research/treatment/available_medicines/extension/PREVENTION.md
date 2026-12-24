# One small prevention trial made two treatments look unusually good

[Wider search](README.md) · [Original prevention review](../PRESSURE.md) · [Counts](supplement.csv) · [Sensitivity analyses](sensitivity.csv)

**Decision. Check the diagnoses and trial product before spending money on a replication.** Neither product has earned a claim that it prevents Alzheimer’s disease. A 52-week comparison of Qinggongshoutao and ginkgo with the same placebo is the most interesting prevention result we found outside the posted-results search. Only ten diagnoses drove the result. Independent evidence for ginkgo is particularly useful for interpreting it.

## What happened in the three arms?

In a [Chinese randomized trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC6732732/) of people with amnestic mild cognitive impairment, both active groups had fewer reported conversions to possible or probable Alzheimer’s dementia. The current [registration](https://clinicaltrials.gov/study/NCT02982603) lists conversion and cognitive change as primary. It has no posted results or linked results paper in the [snapshot](timing.csv). The match is based on setting, intervention, three groups, size, dates and outcomes. The manuscript does not give the NCT number. First submission was in November 2016, after the reported May 2015 start, before December 2017 completion. The [archived primary fields](https://web.archive.org/web/20210509004753/https://www.clinicaltrials.gov/ct2/show/record/NCT02982603) support both outcomes in December 2016. Estimated enrollment was 360. The later record gives 350.

| Comparison | People with conversion at 52 weeks | Crude difference per 100 (95% interval) |
|---|---:|---:|
| Qinggongshoutao vs placebo | 2/174 vs 7/70 | −8.85 (−18.12 to −2.99) |
| Standardized ginkgo vs the **same** placebo | 1/104 vs 7/70 | −9.04 (−18.31 to −2.40) |
| Qinggongshoutao vs ginkgo | 2/174 vs 1/104 | +0.19 (−4.18 to +3.24) |

These are simple differences for people in the full analysis set, without adjustment for centers, repeated assessments or multiple comparisons. The active-to-active contrast is imprecise. There was only **one** placebo sample. A chance excess in that sample would make both treatments look better. The two comparisons do not supply independent replication.

### How much can missing follow-up change this?

The study randomized 175, 105 and 70 people respectively. Two were excluded after randomization. A further 9, 6 and 1 discontinued. The [corrected table](https://pmc.ncbi.nlm.nih.gov/articles/PMC9288847/) reports all ten diagnoses among 165, 98 and 69 protocol completers. Holding those observed counts fixed, assign every other randomized person either outcome.

* Qinggongshoutao could range from 10.29 to 3.14 fewer diagnoses per 100. Under the least favorable assignment the counts are 12/175 vs 7/70. Its interval runs from 12.82 fewer to 3.80 more.
* Ginkgo could range from 10.48 to 2.38 fewer per 100. The corresponding least favorable counts are 8/105 vs 7/70. The interval runs from 12.33 fewer to 6.02 more.

The ranges describe missing outcomes, independently of sampling uncertainty. The intervals illustrate two particular extreme assignments. Neither range addresses misclassification of the ten diagnoses or an unrepresentative control sample. [Calculation](../sensitivity.py)

### How sensitive is the result to a stricter diagnostic cutoff?

The methods and corrected table differ on whether a rating exactly equal to 1 counts. We [enumerated 48 possible sets of case counts](diagnoses.csv), letting any number of the ten reported cases in each arm fall below a stricter cutoff. Both comparisons always use the same placebo cases. We keep denominators and all noncases fixed. This exercise addresses a narrower definition only.

| Placebo cases kept, out of seven | Qinggongshoutao difference per 100 (95% interval) | Ginkgo difference per 100 (95% interval) |
|---|---:|---:|
| Seven | −8.85 (−18.12 to −2.99) | −9.04 (−18.31 to −2.40) |
| Four | −4.56 (−12.69 to −0.01) | −4.75 (−12.87 to +0.76) |
| Three | −3.14 (−10.76 to +0.94) | −3.32 (−10.94 to +1.80) |

Shown with all three active cases retained. **Four** is the fewest changed diagnoses that can make both intervals include zero. In a separate two-sided Fisher test, three fewer placebo diagnoses give P = 0.058 and 0.159. The two procedures use different constructions and are not exact inverses. These are unadjusted, post hoc sensitivity checks. We do not know how many cases had a rating of exactly 1. There is no evidence here that any rating was incorrect. [Code](../diagnoses.py) · [Registry history](history/README.md)

### What needs reconciling?

1. **Definition and timing.** The paper requires clinical criteria plus a global Clinical Dementia Rating of at least 1. The corrected table labels its conversion row greater than 1. The two are different at exactly 1. The corrected percentages among active completers also differ slightly from the displayed counts divided by the headings. For example 2/165 rounds to 1.21%, while the table gives 1.22%. Use the counts provisionally. A blinded review of the visit dates, ratings and diagnostic adjudications could resolve the threshold.
2. **Daily function.** The [correction](https://doi.org/10.1002/trc2.12266) fixes duplicated daily-function and delayed-recall numbers and one sign. It leaves the conversion counts intact. The full-sample comparison across all three groups on daily function gives P = 0.051. The paper describes improvement on cognition, but the change convention needs clarification before interpreting a negative daily score. The study cannot show recovery of previously lost independence. [Original and corrected cells](numeric.csv)
3. **Formulation.** The paper describes the Darentang combination at 7 g twice a day for 52 weeks. The [registry arm description](https://clinicaltrials.gov/api/v2/studies/NCT02982603) describes 70 pills per 7 g for 48 weeks, even though the title and visits refer to 52 weeks. The [manufacturer](https://www.darentang.com.cn/zhcn/product/detail/97.html) and a [Chinese regulator list, p. 162](https://www.nmpa.gov.cn/directory/web/nmpa/images/1745801434390057144.pdf#page=162) describe 50 per 7 g. It is a multicomponent product with plant and animal ingredients. We verified a product listing. Lot comparability, individual constituents reaching the brain, interactions and a current acquisition price remain unknown. The pill counts cannot be used interchangeably.
4. **Harms.** At least one adverse event occurred in 87/174, 43/104 and 30/70 respectively. For Qinggongshoutao the difference vs placebo was +7.14 per 100 (−6.64 to +20.31). The text reports serious events in 2/174 and 4/104 active participants. It gives no clear placebo serious-event numerator in that paragraph. Leave it unknown. Sparse counts cannot establish safety.

The decisive follow-up would verify protocol history and exposure, have independent reviewers recheck the diagnoses, and then require a separate randomized population with complete follow-up for cognition, daily function and harms. There is little reason to pursue the signal if it depends on borderline ratings in a few people.

## Ginkgo has already faced two larger prevention tests

| Study | Exposure and population | Result |
|---|---|---|
| [Three-arm trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC6732732/) | EGb 761, 80 mg twice daily in amnestic mild impairment | The large apparent effect above comes from one treated case. |
| [GuidAge](https://pubmed.ncbi.nlm.nih.gov/22959217/) | 120 mg twice daily in people aged 70 or older reporting memory concerns, up to five years | Probable Alzheimer’s disease in 61/1,406 vs 73/1,414 who received at least one dose. Difference −0.82 per 100 (−2.42 to +0.76). The hazard ratio was 0.84 (0.60–1.18) and hazards varied over time. |
| [GEM](https://clinicaltrials.gov/study/NCT00010803?tab=results) in the first review | 120 mg twice daily in older adults with normal cognition or mild impairment, median 6.1 years | Dementia in 277/1,545 vs 246/1,524. Hazard ratio 1.12 (0.94–1.33). [Report](https://pubmed.ncbi.nlm.nih.gov/19017911/) |

The populations, diagnoses, amounts and time windows differ. These results give little support to a broad prevention claim. They do not directly settle the particular Chinese subgroup. A German [product monograph](https://www.fachinfo.de/fi/pdf/004435) and [manufacturer](https://www.schwabe.de/produkte/tebonin) identify a 120 mg presentation of the named extract. Retail ginkgo products can differ. Bleeding risk and drug interactions matter, particularly with anticoagulants. [NCCIH](https://www.nccih.nih.gov/health/ginkgo)

Symptom treatment after dementia onset is a separate hypothesis. A [2026 synthesis](https://www.cochrane.org/evidence/CD013661_what-are-benefits-and-risks-ginkgo-biloba-cognitive-impairment-and-dementia) reported a small, low-certainty signal for daily function, with marked study variation (I² = 91%). For a different outcome, global status, its English summary places −0.06 outside the reported interval of −1.00 to −0.20. The [Korean summary](https://www.cochrane.org/ko/evidence/CD013661_what-are-benefits-and-risks-ginkgo-biloba-cognitive-impairment-and-dementia) gives −0.60. We excluded this ambiguous point estimate from decisions.

## Additional repurposing checks

* **Cilostazol.** [COMCID](https://pmc.ncbi.nlm.nih.gov/articles/PMC10696485/) tested an oral antiplatelet agent, 50 mg twice a day for 96 weeks. Among participants with mild impairment, 20/78 vs 20/81 developed dementia. The difference was +0.95 per 100 (−12.40 to +14.35), hazard ratio 1.12 (0.60–2.09). The Alzheimer-type counts were 20 vs 19. Global cognition did not improve. A subdural hematoma was considered possibly related. The [US label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=a6292311-9cb2-49ff-b8bf-12e2dbd196cd) contraindicates use in heart failure. In a [separate 24-week add-on trial](https://clinicaltrials.gov/study/NCT01409564?tab=results) daily scores went from 50.17 to 46.33 vs 53.56 to 51.17 in groups of 18. No functional reason to advance.
* **Very low-dose pioglitazone.** [TOMMORROW](https://pubmed.ncbi.nlm.nih.gov/34146512/) tested sustained-release 0.8 mg in cognitively healthy people designated high risk. It stopped early for futility. Mild impairment attributed to Alzheimer’s disease occurred in 39/1,430 vs 46/1,406, hazard ratio 0.80 (99% interval 0.45–1.40). This is an earlier endpoint than dementia. There were fewer deaths, 7/1,531 vs 21/1,507, in a different safety population. A secondary mortality imbalance does not validate cognitive efficacy. The [study completion counts](https://clinicaltrials.gov/study/NCT01931566?tab=results) reflect closure of the study and cannot stand in for tolerability. The formulation is distinct from ordinary diabetes tablets.

[Other memory and daily function results](FUNCTION.md) · [Availability and price checks](PRODUCTS.md) · [How studies were selected](VISIBILITY.md)
