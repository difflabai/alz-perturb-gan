# What held up when we checked the numbers?

**One copied value was outside its own confidence interval. Another trial’s posted control rate does not reproduce its reported difference.** Neither inconsistency identifies a cause. There is no basis here for alleging misconduct. These checks can identify transcription, unit, population and version problems. They cannot establish what happened to a particular participant.

[Clinical review](README.md) · [Methods and replay](METHODS.md) · [Study IDs](groups.tsv) · [Report identifiers](tables/papers.csv)

## Three independent ways to catch mistakes

1. **Start with the groups.** The registry stores allocation, flow, efficacy and safety separately. Read the IDs in each area. Use the denominator for the selected visit or population. For example, the adverse event and efficacy tables reverse group order in [TASCS](https://clinicaltrials.gov/study/NCT02261727?tab=results) relative to participant flow. The [two](https://clinicaltrials.gov/study/NCT01662986?tab=results) [tiotropium registrations](https://clinicaltrials.gov/study/NCT01663987?tab=results) each post the same pooled rate. We used it once.
2. **Check the table itself.** We specified [40 checks](cells.tsv) in 14 publicly readable manuscripts. Of 27 against a separate registry, 19 matched exactly, six coefficients agreed at printed precision and two nausea counts fit the bounds for combining serious and other events. Thirteen checks against entries we transcribed from reports matched exactly. See [numeric comparisons](tables/cell_checks.csv). Comparing different accounts of one trial checks reporting consistency. Replication requires different participants.
3. **Look for notices.** We checked the [PubMed and Crossref records](tables/papers.csv) of [59 selected reports](sources.tsv). On 24 December 2026 we found 11 reports with a linked correction. We also compared original DOI and PubMed ID against the [23 December Retraction Watch snapshot](https://gitlab.com/crossref/retraction-watch-data/-/tree/067a3c4832d22af35b7700c5eea60499e6df102d). [No exact matches](tables/notices.csv) among 74,926 records, including 69,427 retractions and 3,751 expressions of concern. The [Center for Scientific Integrity and Crossref dataset](https://www.crossref.org/documentation/retrieve-metadata/retraction-watch/) has less comprehensive coverage of corrections. Missing links or identifiers and future updates can change these findings.

## Specific inconsistencies and their consequences

| Check | Observation | Decision |
|---|---|---|
| TEAM-AD vitamin E | The [manuscript, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC4109898/#T2) gives 50.00 for a placebo follow-up mean with 95% limits 38.82–43.17. The [journal](https://jamanetwork.com/journals/jama/fullarticle/1810379) gives 41.00. | Use the corrected version. The reported treatment contrast in change is +3.15 (0.92–5.39) in both the manuscript and [registry](https://clinicaltrials.gov/study/NCT00235716?tab=results). That estimate also equals −13.81 minus −16.96. |
| BOREAS dupilumab | [Registry](https://clinicaltrials.gov/study/NCT03930732?tab=results) rates 0.776 and 1.01 subtract to −0.234, while the reported rate difference is −0.324. The control implied by subtraction is 1.100. Its limits 0.931 and 1.301 have geometric mean 1.101. The [label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=595f437d-2729-40bb-9c62-c8ece1f82780) and [report](https://pubmed.ncbi.nlm.nih.gov/37272521/) give 1.10. | Keep both records visible. The label and report differ slightly on rate ratio, 0.71 versus 0.70. The parallel [NOTUS check](tables/dupilumab.csv) is consistent to 0.001. A log-symmetric interval is a diagnostic assumption. We did not infer a corrected patient count. |
| VALAD valacyclovir | [Registry](https://clinicaltrials.gov/study/NCT03282916?tab=results) adjusted cognitive contrast +3.91 (1.03–6.80). [Report](https://pubmed.ncbi.nlm.nih.gov/41405855/) +3.93 (1.03–6.83). Registry flow shows 91 completers, the report 93. | Both indicate greater worsening on treatment. Retain the different estimates and completion counts. The available summaries do not reconcile these differences. |
| REACT roflumilast | [Registry](https://clinicaltrials.gov/study/NCT01329029?tab=results) lists 82/973 versus 29/972 leaving with adverse events as the coded reason. [Paper](https://pubmed.ncbi.nlm.nih.gov/25684586/) uses 104/968 versus 52/967 associated withdrawals. | Different denominators and counts. Both differences exceed the local five-per-100 threshold (+5.44 and +5.37). The records do not establish identical definitions. |
| MACRO azithromycin | [Manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC3220999/) and [journal](https://www.nejm.org/doi/full/10.1056/NEJMoa1104623) agree on 142 versus 110 with audiometric decline but give 27% versus 21% and 25% versus 20%, respectively. | Hearing harm matters. We did not reverse-engineer an audiometry denominator. The registry’s 420 and 426 are for a different, continuous paired-hearing measure. |
| Galantamine and higher-dose donepezil | Registry other-event nausea counts are 85 and 113 on treatment. Both trials also show one person on treatment with serious nausea. Reports give [86](https://pmc.ncbi.nlm.nih.gov/articles/PMC3937252/) and [114](https://pmc.ncbi.nlm.nih.gov/articles/PMC3068609/#T4). | Both totals are possible. Without overlap data the number of distinct people lies between the larger category count and the sum, capped at the arm size. We use the explicitly named category. |
| SPRINT pressure treatment | The original serious kidney event counts [193 vs 117](https://pmc.ncbi.nlm.nih.gov/articles/PMC4689591/#T3) became [193 vs 115](https://pmc.ncbi.nlm.nih.gov/articles/PMC9907774/#T3) in the final intervention analysis. The latter also reports 201 vs 120 when emergency visits count. | Use the final serious event definition. Do not combine updates or count emergency visits twice. |
| HORIZON atrial fibrillation | The [pivotal paper](https://pubmed.ncbi.nlm.nih.gov/17476007/) reports 50 vs 20 serious cases. The [label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=f94a5c9e-74bc-d09e-cd65-394b2a5de2ad) gives 50 vs 17 adjudicated cases. | Use the labeled adjudicated counts for arithmetic and retain the signal. The separate post-hip-fracture trial has different patients. |

## What the correction notices say

| Report and notice | Scope and handling |
|---|---|
| [Original SPRINT](https://www.nejm.org/doi/full/10.1056/NEJMx170008) | Calculation of baseline cardiovascular risk. The later safety analysis is available. |
| [SPRINT extended follow-up](https://pmc.ncbi.nlm.nih.gov/articles/PMC12289380/) | Incorrect axis for the combined mild impairment or probable dementia outcome. Keep probable dementia separate. |
| [TEAM-AD](https://jamanetwork.com/journals/jama/fullarticle/1841950) | Table 2 and two figures. See corrected cell above. |
| [Ginkgo](https://jamanetwork.com/journals/jama/fullarticle/183062) | US sales statement. We use the randomized outcome. |
| [Galantamine](https://pmc.ncbi.nlm.nih.gov/articles/PMC4208703/) | The maintenance period began in month four. The minimum stable dose in the figure was 16 mg/day. |
| [MACRO](https://www.nejm.org/doi/full/10.1056/NEJMx120012) | Respiratory questionnaire changes. The corrected means imply a 2.2-point advantage. |
| [Roflumilast pair](https://doi.org/10.1016/S0140-6736%2810%2961541-3) | Verified journal, date, volume, issue and page. Could not verify what changed. Use the two registry results and label for these trials. |
| [PANTHEON](https://doi.org/10.1016/S2213-2600%2814%2970085-2) | Verified notice metadata only. Withhold advancement. A separate trial also limits generalization. |
| [FREEDOM](https://www.nejm.org/doi/full/10.1056/NEJMx090058) | Investigator names in the appendix. Use posted fracture counts. |
| [Annual vitamin D](https://jamanetwork.com/journals/jama/fullarticle/186060) | Denominators for the proportion falling. Use 1,131 and 1,125. The 837 and 769 were the numbers of people who fell. |
| [Zoledronic acid extension](https://doi.org/10.1002/jbmr.1744) | Missing investigator acknowledgments. Use the randomized extension pair. |

See the [blood-pressure source audit](PRESSURE.md) for a further example where choosing the right denominator changes the magnitude of a prevention estimate.

[Clinical review](README.md) · [Absolute risks](tables/supplement.csv) · [Trial extracts](tables/records.csv) · [Market information](ACCESS.md)

## What happens when a study drops a site?

The FREEDOM [paper](https://pubmed.ncbi.nlm.nih.gov/19671655/) says 7,868 enrolled. The [trial record](https://clinicaltrials.gov/study/NCT00089791?tab=results) lists 7,808. The [FDA statistical review, PDF pages 181–183](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2010/125320s000statr.pdf#page=181) explains the 60. It records informed-consent irregularities and noncompliance at site 803. The sponsor excluded the site before unblinding. The clinical reviewer agreed with the exclusion, and the review reports similar results when including everyone. We do not have those individual observations.

| Population | Denosumab | Placebo | How to reconcile |
|---|---:|---:|---|
| Randomized, FDA Table 3.2 | 3,933 | 3,935 | Start here |
| Registry flow and secondary fracture counts | 3,902 | 3,906 | Remove 31 and 29 for the site |
| FDA Tables 3.5 and 3.6 | 3,879 | 3,883 | Also remove 23 undosed in each arm |
| Adverse events in the registry | 3,886 | 3,876 | Seven assigned placebo received treatment. Count by exposure. |
| Primary spine films, Table 3.3 | 3,702 | 3,691 | Baseline and at least one later observation. Last observation carried forward. |

The secondary counts agree. On registry denominators **238 vs 293** with nonvertebral fractures gives −1.40 per 100. The FDA denominator gives −1.41. With **26 vs 43** hip fractures the corresponding crude differences are −0.43 and −0.44. The FDA notes that the 36-month absolute hip reduction interval includes zero (Table 3.6), even though the hazard ratio is 0.60 (0.37–0.97). The printed survival estimates, adjusted absolute effect and arithmetic on case counts answer different questions. A crude interval cannot resolve this.

**Stress test.** Give the excluded site any combination of outcomes, holding all registry outcomes fixed. The raw nonvertebral difference stays negative from −2.13 to −0.61 per 100. It can miss our one-per-100 margin. The hip difference ranges from −1.17 to +0.36. To erase its direction with no additional placebo cases would require at least 17 hip fractures among 31 excluded denosumab recipients. This is an extreme mathematical scenario. The observed trial gives no reason to assume it happened. Counting all exclusions from the FDA dosed set also leaves the nonvertebral point difference negative, by as little as 0.02 per 100. These bounds cover exclusions alone. They do not cover censoring, event misclassification or statistical uncertainty. [Recalculation](freedom.py) · [Six comparisons](tables/freedom.csv)

The primary radiographic analysis has further exclusions. Forcing every possible outcome for those without qualifying films in the registry alone gives −10.06 to +0.57 per 100. Including the dropped site too gives −10.72 to +1.35. Neither reconstruction identifies how many people with a final film missing after an earlier observation actually fractured.
