# What was measured, and when was it chosen?

[Wider review](../README.md) · [Selection](PLAN.md) · [Registry dates and archived links](records.csv) · [Manual comparisons](readings.tsv) · [Source documents](documents.csv)

**The original outcomes give less support to pursuing metformin for memory or candesartan specifically for cognition.** In each case the favorable test is absent from the original primary field. Both studies still help choose a better experiment. For vitamin K1, the distinction between all clinical fractures and low-trauma fractures was present in the study history. That makes the weaker low-trauma result more relevant to the original question.

An amended registry entry does **not** show why a change was made. Dates below are dates on documents, submission dates for the displayed registry fields, or dates for the trial itself. Those can be years apart. We have no private amendments, individual outcomes or record of when investigators first saw unblinded data.

## Candesartan compared with lisinopril

The question is whether either option better preserves memory and independence in people who need blood pressure treatment and have mild cognitive impairment. A faster timed test on its own cannot answer that question.

| When | What can be checked |
|---|---|
| November 2013 | The [original primary field](https://web.archive.org/web/20210324200725/https://clinicaltrials.gov/ct2/show/record/NCT01984164) specifies the EXAMINER executive composite. The study began in August 2014. |
| February 2015 | [Protocol version 9](https://cdn.clinicaltrials.gov/large-docs/64/NCT01984164/Prot_SAP_001.pdf#page=25) specifies EXAMINER in the primary analysis. [PDF page 14](https://cdn.clinicaltrials.gov/large-docs/64/NCT01984164/Prot_SAP_001.pdf#page=14) includes Trail Making as an additional measure. The file was uploaded to the registry in October 2020. |
| December 2018 | The [registry](https://clinicaltrials.gov/study/NCT01984164) gives 3 December for primary completion. |
| January 2020 | [Protocol version 17 with analysis plan](https://pmc-oa-opendata.s3.amazonaws.com/PMC7411539.1/jamanetwopen-3-e2012252-s001.pdf#page=39) lists Trail Making A, B and B minus A as well as EXAMINER for executive function. The [2020 paper](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2769104) uses both tests. |
| February 2021 | The later [primary outcome fields](https://clinicaltrials.gov/study/NCT01984164?tab=results) include Trail Making B minus A and EXAMINER. The archived table dates that version of the fields to 2 February. This does not date the decision to add the test. |

**Results.** On EXAMINER the treatment effect was −0.03 (95% interval −0.08 to +0.03). The paper’s initial estimate on Trail Making B minus A favored candesartan by 13.6 seconds (3.7 to 23.6). The baseline-adjusted estimate favored it by 14.32 seconds (4.49 to 24.16). [Supplementary Table 5 and its footnote](https://pmc-oa-opendata.s3.amazonaws.com/PMC7411539.1/jamanetwopen-3-e2012252-s002.pdf#page=8) define this as a difference in slopes per visit over three visits. Simply subtracting the adjusted final means, 87.23 and 111.37, gives a different quantity. Participants on candesartan started slower. The paper found no clear difference on instrumental activities of daily living. See [the safety and attrition comparison](../../AD.md).

### Which baseline standard deviation fits?

The [article text and Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7411539/) give **8.0 and 86.0 seconds** respectively on Part B for candesartan. Eighteen of 87 participants were recorded at the 300-second cap. Given the arm mean of 156.0, even placing everyone else at a single common time forces a sample SD of at least **73.9 seconds**, allowing for rounding. We can go further.

| Baseline time on Part B | Lisinopril | Candesartan |
|---|---:|---:|
| Reported in Table 1, mean (SD) | 130.6 (78.7) | 156.0 (86.0) |
| Restored from people at and below the limit | 130.60 (78.66) | 155.97 (86.05) |
| Restored from completers and dropouts | 130.57 (78.65) | 156.01 (86.04) |

The first split uses the counts at the cap and summary statistics below the cap. The second uses [Supplementary Table 1](https://pmc-oa-opendata.s3.amazonaws.com/PMC7411539.1/jamanetwopen-3-e2012252-s002.pdf#page=2). It separates the same participants by completion, 64 plus 25 on lisinopril and 77 plus 10 on candesartan. We combined within-group sums of squares and the weighted squared distances between group and arm means. Small differences are expected from rounding. Two partitions of the same sample support **86**, so the text appears to have lost a digit. This is an internal consistency check. It does not replicate the clinical effect. [Inputs](trails.tsv) · [Recalculation](trails.csv) · [Code](../../trails.py)

**Decision.** Keep the comparison for a pressure-matched trial with complete follow-up of daily tasks, memory, harms and incident dementia. The timed task is supportive. An independently dated analysis plan from before outcome review could clarify its status. The original primary composite and the functional outcomes do not establish superiority.

## Four cheaper candidates

| Treatment | What changed or stayed consistent | Consequence |
|---|---|---|
| **Metformin for mild impairment** | The [original 2008 primary field](https://web.archive.org/web/20130520045211/http://www.clinicaltrials.gov/ct2/show/record/NCT00620191) specifies ADAS-Cog. The secondary field lists a plasma biomarker. The primary field dated March 2013 includes total recall, after February 2012 primary completion. The [publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC5079271/) calls both primary. | The favorable recall result is weaker evidence for confirmation. [Both arms](https://clinicaltrials.gov/study/NCT00620191?tab=results) improved on recall. ADAS-Cog did not favor metformin. A dated original plan describing recall or an independent clinical result would be informative. |
| **Resveratrol for Alzheimer’s** | [The earlier wording](https://web.archive.org/web/20210306061158/https://www.clinicaltrials.gov/ct2/show/record/NCT01504854) already included daily function as a secondary outcome, with assessments at baseline, 26 and 52 weeks. The later secondary field emphasizes 52 weeks. | Daily function was a planned question. Evidence remains [secondary, small and formulation dependent](../FUNCTION.md). |
| **Nicotine patch in mild impairment** | In the [March 2021 capture](https://web.archive.org/web/20210323064753/https://clinicaltrials.gov/ct2/show/record/NCT02720445) the original primary test was still the continuous performance task. The [2024 protocol, p. 12](https://cdn.clinicaltrials.gov/large-docs/45/NCT02720445/Prot_000.pdf#page=12) describes baseline outliers, incompatible computer software and missing data. It states the team had not seen follow-up results for the replacement test at the decision. [The 2025 plan](https://cdn.clinicaltrials.gov/large-docs/45/NCT02720445/SAP_001.pdf#page=13) uses immediate word recall. | [Posted results](https://clinicaltrials.gov/study/NCT02720445?tab=results) include both. At 24 months the reaction-time variability difference was −0.545 ms (−1.474 to +0.383), immediate recall +0.367 (−0.783 to +1.516). The older heading refers to month 25. Neither result resolves the [poor functional and withdrawal results](../FUNCTION.md). |
| **Vitamin K1 and fracture** | [September 2005 wording](https://web.archive.org/web/20120519083259/http://clinicaltrials.gov/ct2/show/record/NCT00150969) specifies fragility fracture among secondary outcomes. In February 2012 the field covers all clinical fractures including fragility fractures. Both name density as primary. Recruitment began in 2002. The [2008 paper](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.0050196) reports both fracture definitions. | Prioritize the 4 vs 10 women with a low-trauma fracture over the broader 9 vs 20 signal. The [low-trauma interval](../FRACTURES.md) includes no benefit. This is insufficient evidence in high-risk osteoporosis. |

## Checks in both directions

* **Losartan and COPD.** The [November 2021 record](https://web.archive.org/web/20211128100857/https://clinicaltrials.gov/ct2/show/record/NCT02696564) has CT density as primary, with no secondary field supplied. The [protocol](https://cdn.clinicaltrials.gov/large-docs/64/NCT02696564/Prot_SAP_000.pdf#page=16) includes other outcomes. The registry [explicitly classifies the flare counts as post hoc](https://clinicaltrials.gov/study/NCT02696564?tab=results). The [hospitalization signal](../FLARES.md) needs a primary test.
* **Azithromycin.** In [MACRO](https://web.archive.org/web/20210514174220/https://www.clinicaltrials.gov/ct2/show/record/NCT00325897) both primary descriptions specify time to first flare. The wording evolves while the outcome remains recognizable. The [one-year count](../../COPD.md) adds an absolute sense of scale.
* **Vitamin D and respiratory outcomes.** The first [Lung VITAL primary heading](https://web.archive.org/web/20210420190624/https://clinicaltrials.gov/ct2/show/record/NCT01728571) was broader than a flare count. Yet the [reproduced original grant, p. 17](https://cdn.clinicaltrials.gov/large-docs/71/NCT01728571/Prot_SAP_000.pdf#page=17) explicitly included exacerbations. A registry-only judgement would miss that.
* **Qinggongshoutao and ginkgo.** The [original primary list](https://web.archive.org/web/20210509004753/https://www.clinicaltrials.gov/ct2/show/record/NCT02982603) included both conversion and cognition. The [threshold used to count cases](../PREVENTION.md) still matters. The entry dates to after the start of enrollment.
* **Valacyclovir.** The [original amyloid outcome and later cognitive outcome](https://web.archive.org/web/20210321125030/https://clinicaltrials.gov/ct2/show/record/NCT03282916) exchanged roles. The later primary wording dates to June 2018, well before September 2024 primary completion. [Cognition was worse](https://pubmed.ncbi.nlm.nih.gov/41405855/) on treatment. Changes can precede unfavorable results too.
* **Benfotiamine.** The [file labeled protocol and analysis plan](https://cdn.clinicaltrials.gov/large-docs/38/NCT02292238/Prot_SAP_000.pdf#page=1) includes results. Its label alone cannot establish an advance plan. The [archived field](https://web.archive.org/web/20210324020113/https://clinicaltrials.gov/ct2/show/record/NCT02292238) supports a primary cognitive endpoint.

## Scope and reproducibility

The [plan](PLAN.md) specified 79 trials after seeing the results. This includes the 68 index registrations, eight additional article matches and three examples. The set is different from the initial name panel. [69 classic tables](records.csv) were recoverable. They span May 2009 through March 2023. **33** captures predate updates to those records. A later update need not involve any outcome. Each capture compares the fields labeled original and current **at that time**, and records dates printed beside those fields if supplied. Those dates cannot establish the first appearance of a difference.

| Original field vs description at capture | Primary | Secondary |
|---|---:|---:|
| Marked the same or identical text | 20 | 11 |
| Separate, differing text | 40 | 43 |
| Original unavailable | 9 | 15 |
| No usable capture | 10 | 10 |

For all 40 with differing primary text we [recorded a judgement](readings.tsv). The core question remained recognizable in 24. In 10 the scope, detail or list of outcomes warrants further comparison. Five retained the original question with an additional primary endpoint, and one exchanged primary and secondary roles. These are descriptive judgements. They are neither rates of undisclosed switching nor findings of misconduct. We did not systematically classify every difference in secondary wording. A change from an earlier to a later field may reflect timing, reporting requirements, regional differences, an analysis amendment or correction of a registry error.

The [archive code](../../archive_check.py) checks each trial identifier, compares six normalized fields, stores only dates, counts, hashes, links and comparison labels, and verifies [15 selected PDFs](documents.csv). Full text, archived pages and trial files remain outside the repository. A version date on a PDF and its registry upload timestamp are recorded separately. The [replay instructions](../VISIBILITY.md) distinguish checks on published numbers from rereading the captures. We could not retrieve the other ten classic tables. The current histories remain accessible via each study’s ClinicalTrials.gov record where available.
