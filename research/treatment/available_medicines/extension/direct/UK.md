# A trial with 188, 182, 181 and 149 people

**The UK GAL-GBR-2 trial answers the most relevant question here.** On a 60-point measure of everyday impairment, the difference at 52 weeks was 0.21 points in favor of galantamine. The groups both declined. The result leaves some clinically relevant differences possible and cannot establish equivalence.

[Decision and cost](README.md) · [Other trials](TRIALS.md) · [Public inputs](function.tsv) · [Calculated contrasts](contrasts.csv) · [Methods](METHODS.md)

## Who was counted?

The [article abstract](https://pubmed.ncbi.nlm.nih.gov/12875613/) describes a randomized UK trial at 18 clinics. Participants scored 9–18 on the Mini-Mental State Examination (MMSE). The [Oregon review, pages 135–137](https://www.ohsu.edu/sites/default/files/2019-01/Alzheimers_final_report_original_APR_05.pdf#page=135) lists Janssen and Shire funding. Prior galantamine or donepezil use and recent cholinesterase inhibitors were exclusions.

[IQWiG, pages 93–101](https://www.iqwig.de/download/a05-19a_final_report_cholinesterase_inhibitors_in_alzheimers_disease.pdf#page=93) describes open treatment with blinded raters, an adequate randomization plan and unclear concealment. Rater blinding could have been compromised by conversation with caregivers. Doses varied with tolerability. Galantamine was taken twice a day, with 71% reaching 24 mg daily. Donepezil was taken once daily, with 69% reaching 10 mg. The primary outcome was the caregiver-rated Bristol Activities of Daily Living Scale.

| Source and population as described | Galantamine | Donepezil | Total |
|---|---:|---:|---:|
| [IQWiG trial groups, PDF page 96](https://www.iqwig.de/download/a05-19a_final_report_cholinesterase_inhibitors_in_alzheimers_disease.pdf#page=96) and [AHRQ safety table](https://www.ncbi.nlm.nih.gov/books/NBK556560/table/appg.tab3/?report=objectonly) | 97 | 91 | 188 |
| [Publication abstract](https://pubmed.ncbi.nlm.nih.gov/12875613/), described there as randomized | 94 | 88 | 182 |
| [French HAS assessment, page 32](https://www.has-sante.fr/upload/docs/application/pdf/annexe_1.pdf#page=32), primary functional analysis | 94 | 87 | 181 |
| [Sponsor’s completed count, Table 7](https://www.iqwig.de/download/a05-19a_abschlussbericht_cholinesterasehemmer_bei_alzheimer_demenz.pdf#page=359) | 78 | 71 | 149 |

The first and last rows reconcile exactly. These records do not explain why the abstract describes six fewer people as randomized or which additional person the HAS analysis omits. We keep all four totals. An analysis that carries earlier values forward can include more people than the number finishing.

## What happened to function and cognition?

The [AHRQ appendix, Table G.3](https://effectivehealthcare.ahrq.gov/sites/default/files/pdf/cer-223-clinical-alzheimers-type-dementia_0.pdf#page=476) labels each uncertainty below as a standard error (SE), despite a generic heading mentioning standard deviation. We used the value next to each number. A positive difference favors galantamine. For Bristol, that means subtracting the galantamine loss from the donepezil loss.

| Measure at one year | Galantamine mean change (SE) | Donepezil mean change (SE) | Oriented difference and approximate 95% interval |
|---|---:|---:|---:|
| Bristol, increased impairment | +2.46 (0.71) | +2.67 (0.74) | **+0.21** (−1.80 to +2.22) |
| MMSE, decreased cognition | −0.52 (0.39) | −1.58 (0.42) | **+1.06** (−0.06 to +2.18) |

These are reconstructed normal intervals with zero covariance. The [original analysis as summarized by IQWiG](https://www.iqwig.de/download/a05-19a_final_report_cholinesterase_inhibitors_in_alzheimers_disease.pdf#page=167) adjusted for age and screening MMSE, carried the last observation forward and reported P > 0.5 for the Bristol comparison. [AHRQ’s summary](https://www.ncbi.nlm.nih.gov/books/NBK556549/table/ch9.tab1/) gives 39.3% vs 39% whose function held steady or improved and a standardized difference of −0.03 (−0.32 to +0.26) on the impairment scale. That sign reverses when reporting preservation. We did not reverse-engineer responder counts from these percentages.

* Our research margin is **1.8 Bristol points**. The reconstructed interval reaches roughly that distance in favor of donepezil and extends beyond it in favor of galantamine. Rounding alone matters near the endpoint.
* [HAS](https://www.has-sante.fr/upload/docs/application/pdf/annexe_1.pdf#page=32) identifies a **six-point** difference as the trial’s clinical hypothesis. Even using the maximum possible standard error for the difference, 0.71 + 0.74, gives a normal interval of −2.63 to +3.05. This [covariance check](bristol.csv) covers uncertainty from the two SEs only. Incorrect imputation and incomplete follow-up can introduce additional bias. The trial had no clear equivalence design.
* Decline was detectable within the donepezil arm on MMSE. That fact alone says nothing about the difference between arms. The overall cognitive comparisons were inconclusive. Better ADAS-cog results in the subgroup starting at MMSE 12–18 lack a reported treatment-by-subgroup interaction or confirmed advance plan. They do not overrule the primary result.

## Why the withdrawal count matters

The German [IQWiG report, PDF page 359, printed page 337](https://www.iqwig.de/download/a05-19a_abschlussbericht_cholinesterasehemmer_bei_alzheimer_demenz.pdf#page=359) contains Janssen-Cilag’s response, Table 7, citing the GAL-GBR-2 clinical study synopsis. We read the scanned table and [entered the six mutually exclusive rows](uk_flow.tsv). The English report confirms [19 vs 20 discontinuations](https://www.iqwig.de/download/a05-19a_final_report_cholinesterase_inhibitors_in_alzheimers_disease.pdf#page=100).

| Sponsor category | Galantamine | Donepezil |
|---|---:|---:|
| Stopped due to an adverse event | 11 | 11 |
| Died | 2 | 3 |
| Inadequate response | 0 | 2 |
| Withdrew consent | 4 | 1 |
| Other reason | 2 | 3 |
| Completed | 78 | 71 |
| **Total** | **97** | **91** |

* The [sponsor categorization](uk_rates.csv) gives **−0.75 adverse-event stops per 100** (95% interval −10.36 to +8.66). [AHRQ](https://www.ncbi.nlm.nih.gov/books/NBK556560/table/appg.tab3/?report=objectonly) gives 13/97 vs 12/91, **+0.22** (−9.82 to +10.07). The Oregon review gives the latter percentages too. Adding every death to the sponsor’s adverse-event category gives 13 vs 14, which still fails to reconcile both arms. These could be different definitions of leaving treatment and leaving the study. The distinction remains unresolved.
* [AHRQ’s other counts](risks.csv) show 18 vs 18 serious events measured as people affected, 16 vs 8 people falling and 2 vs 3 deaths. The fall difference was **+7.70 per 100** (−2.03 to +17.33). These imprecise, selected comparisons provide a reason to track falls. They cannot establish a drug-specific excess or equal safety.

## How little additional decline could change the direction?

The sponsor reports 17 exits for reasons other than death per group. As an illustration, apply additional mean losses of g and d Bristol points to those 17 people on each side. Using the full sponsor denominators gives an approximate preservation difference of **0.21 − 17g/97 + 17d/91**. This adds departures to the published contrast. We do not know which visits were observed, which participants had scores carried forward, or their analysis weights.

| Change in the difference | Additional loss per affected person in one group, assuming no additional loss in the other |
|---|---:|
| Equal mean decline | 1.20 points on galantamine |
| Reach our margin favoring donepezil | 11.47 points on galantamine |
| Reach our margin favoring galantamine | 8.51 points on donepezil |

These [conditional calculations](uk_sensitivity.csv) leave deaths separate. They are neither confidence limits nor measured decline. Reversing the sign is much easier than demonstrating a meaningful treatment advantage. The most useful missing information is the observed daily function trajectory by treatment assignment, including after stopping.
