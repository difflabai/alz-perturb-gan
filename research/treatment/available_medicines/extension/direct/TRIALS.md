# What do the other direct trials add?

**No independent comparison establishes superior daily function on galantamine.** The Japanese study favored donepezil by a potentially important amount at one year. It cannot by itself establish a treatment difference. The European and Chinese trials were too short for our 24-week threshold. A separate combination trial leaves the scale direction unresolved.

[Decision](README.md) · [UK year-long trial](UK.md) · [Selection notes](selection.tsv) · [Raw aggregate inputs](function.tsv) · [Contrasts](contrasts.csv) · [Safety counts and intervals](risks.csv) · [Replay](METHODS.md)

All comparisons below put galantamine first. Positive score contrasts favor galantamine after accounting for scale direction. Positive event differences mean more affected on galantamine. Intervals are unadjusted and conditional on the stated denominators.

## Japan, one year

[Shimizu and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC4439833/) compared three treatments in one clinic. Participants selected envelopes. The study was open, excluded concomitant centrally acting drugs and used oral galantamine 24 mg daily and donepezil 5 mg daily. Prior lifetime exposure is unclear. Both Eisai and Janssen were among the funders.

* [Figure 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4439833/#F1) gives 25 assigned per arm, 19 completing on each of these drugs and 17 on rivastigmine. Adverse events accounted for one vs two exits. The [Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC4439833/#T2) sex counts sum to 17 for galantamine and 19 for rivastigmine, opposite their column totals. The next table gives no visit-specific sample sizes.
* [Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC4439833/#T3) gives mean Functional Activities Questionnaire scores of **12.3 → 13.4 → 15.9** vs **13.4 → 14.4 → 12.6** at entry, six and twelve months. Higher scores mean worse function on a [0–30 scale](https://cdn.clinicaltrials.gov/large-docs/72/NCT03052972/SAP_001.pdf#page=10). Mean changes at six months differed by −0.1 after orientation. At twelve months the difference in changes was **−4.4**. The final scores alone differed by −3.3 (approximate 95% interval −8.04 to +1.44 if 19 per arm). These answer different questions.
* At one year, [changes](contrasts.csv) on cognition also favored donepezil by 2.2 MMSE points and 4.8 ADAS-cog points. The arms started apart. Intervals calculated from the final levels both include zero. There were many scales and visits.

### Can the reported P value settle it?

No. The reported P < 0.01 tests the galantamine group against its own baseline. The comparison of interest requires the variance of changes **in both groups**. We assumed the same 19 people at both visits. The paired t result then requires a baseline-to-final correlation above about 0.716 in the galantamine group using rounded means and standard deviations.

We [varied both correlations](paired.csv) over 0, 0.50, 0.75 and 0.90. Eight of the 16 scenarios fit the reported paired result. Five of those eight exclude zero in a conservative t interval with 18 degrees of freedom. This count is a sensitivity check, with no probabilities assigned to the correlations.

| Assumed correlations, galantamine and donepezil | Oriented difference in mean change | Approximate 95% t interval |
|---|---:|---:|
| 0.75 and 0 | −4.4 | −10.21 to +1.41 |
| 0.75 and 0.50 | −4.4 | −8.87 to +0.07 |
| 0.75 and 0.75 | −4.4 | −8.02 to −0.78 |
| 0.90 and 0.90 | −4.4 | −6.73 to −2.07 |

For a separate missing-data check, let x be the difference favoring galantamine among the six missing people per group. The full difference would be (19 × −4.4 + 6x) / 25. With x = 0 the estimated effect is −3.34. The missing groups would need a [gap of +13.93](missing.csv) to reach zero. That is a large departure. We still need the actual sample sizes, paired changes and scoring after stopping. Exact denominators, unblinded reporting and whether the scale was chosen in advance matter even if that departure seems unlikely.

## China, 16 weeks

The [GAL-CH-100 report](https://pmc.ncbi.nlm.nih.gov/articles/PMC3518285/) describes a randomized, double-blind comparison at nine hospitals, sponsored by Xian-Janssen. People already on cholinesterase inhibitors had a washout. The arms used different titration schedules. Of 116 vs 117 randomized, 110 vs 108 had at least one follow-up cognitive assessment for efficacy and 99 vs 99 completed. The authors report no missing-data imputation.

The [2006 record](https://doi.org/10.3760/j.issn:1006-7876.2006.06.005) has the same 233 participants, 16 weeks, 110 vs 108 efficacy counts, response percentages and distinctive pair of serious reactions as the 2012 publication. We treated this as one trial. The [indexed earlier abstract](https://openalex.org/W3030056500) gives P = 0.098 for the cognitive total and P = 0.447 for daily function. Selected cognition and speech results favorable to galantamine and a sleep result favorable to donepezil cannot substitute for the primary cognitive comparison.

The later report gives 2.0 vs 3.1 points of improvement on ADCS-ADL with spreads of 12.1 and 10.1. Assuming these are standard deviations and 99 people per arm supplied scores gives **−1.10** (approximate 95% interval −4.20 to +2.00). The score-specific counts are unavailable. This unadjusted calculation cannot reconstruct the original center-adjusted test.

**The digestive percentages need clarification.** [Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC3518285/#t3-ndt-8-571) lists 51/116 vs 54/117 with any adverse event, printed as 44% vs 47%. Under ordinary rounding 54/117 is 46%. If both digestive percentages use these denominators and count affected people, 30% vs 48% implies 35 vs 56. A subset with 56 people cannot fit inside 54. We [checked the possible integer counts](rounding.csv) and left those percentages out of the risk estimates. We retained the table’s nausea counts of 15 vs 25 and the [flow chart](https://pmc.ncbi.nlm.nih.gov/articles/PMC3518285/#f1-ndt-8-571) adverse-event exits of 6 vs 10. Both unadjusted intervals include zero.

## Europe, 12 weeks

[Jones and colleagues](https://pubmed.ncbi.nlm.nih.gov/14716700/) randomized 56 vs 64 people without prior cholinesterase treatment at 14 centers. The [Oregon review](https://www.ohsu.edu/sites/default/files/2019-01/Alzheimers_final_report_original_APR_05.pdf#page=87) identifies Eisai and Pfizer funding. Treatment was open. Only cognitive ratings were blinded. The primary assessments were clinician and caregiver satisfaction with treatment. Differences in dosing frequency, titration and additional visits could all affect satisfaction.

A [UK assessment, PDF pages 133–137](https://njl-admin.nihr.ac.uk/document/download/2001243#page=135) estimated secondary Disability Assessment for Dementia (DAD) scores from a graph on a 0–40 scale. At 12 weeks, scores changed by about −0.3 vs +1.6 in 52 vs 60 observed patients. With earlier values carried forward, the changes were −0.4 vs +1.5 in 55 vs 64. The implied **−1.9 points** favors donepezil under either analysis. These figure estimates lack reliable standard errors. One galantamine participant was still absent. This trial used a different reporting scale and much shorter follow-up than [the 24-month placebo comparison](../../AD.md).

[The next page](https://njl-admin.nihr.ac.uk/document/download/2001243#page=136) gives actual counts. Unscheduled visits due to dose tolerability affected 13/56 vs 3/64 people, **+18.53 per 100** (6.26 to 31.45). Vomiting affected 7 vs 0, nausea 13 vs 10 and withdrawals due to adverse events 4 vs 3. Staying at the maximum dose until the last visit was less common with galantamine. A result conditional on who tolerated the highest dose would lose the benefit of random assignment. The [abstract](https://pubmed.ncbi.nlm.nih.gov/14716700/) reports digestive events in 46% vs 25%, directionally opposite the Chinese text.

## Other comparisons and limitations

* **Added to memantine.** [Shao and colleagues, Tables 1–3](https://e-century.us/files/ijcem/8/2/ijcem0004028.pdf#page=2) report five groups of 22, with galantamine reaching 12 mg daily and donepezil 10 mg daily. At 24 weeks the listed ADL score moved from 35.04 to 30.90 vs 35.13 to 31.40. The change difference is −0.41. The authors treat lower scores as better despite naming ADCS-ADL, for which [higher scores usually indicate better function](https://pmc.ncbi.nlm.nih.gov/articles/PMC8165732/). Three people left across the trial, including one on donepezil with liver toxicity. Table sizes stayed at 22. Scoring, missing observations, blinding and the direct statistical comparison remain unclear. We left the direction unassigned.
* **Cognition, behavior and sleep.** [Pakdaman et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4386115/#T3) used a computer-generated sequence in an open four-arm comparison excluding current cholinesterase inhibitor treatment. At 16 months the mean changes differed by −0.3 MMSE points and −0.7 oriented ADAS-cog points. Ten vs nine of the 66 per arm left. The [tables](https://pmc.ncbi.nlm.nih.gov/articles/PMC4386115/#T6) lack per-visit denominators. A [12-month open comparison](https://pubmed.ncbi.nlm.nih.gov/24164733/) centered on behavior and an [eight-week blinded comparison](https://pubmed.ncbi.nlm.nih.gov/16327351/) on sleep. We found no usable long-term direct daily-function estimate there.
* **Enzyme activity.** A [Novartis-sponsored 13-week comparison](https://pmc.ncbi.nlm.nih.gov/articles/PMC4046577/#T2) measured cerebrospinal fluid enzymes. Six of 21 vs none of 20 experienced diarrhea. Neither enzyme changes nor selection of completers establishes preservation of everyday skills.
* **Unclear allocation.** In [Italian practice](https://pubmed.ncbi.nlm.nih.gov/15537474/), the six-month instrumental activity scores declined 0.75 vs 0.58, basic activities 0.86 vs 0.44. The report describes a subset as pseudo-randomized. We could not establish actual random allocation between drugs from the abstract, despite its trial indexing.
* **Multiple comparisons.** We applied two-sided Fisher tests with a Holm correction across all [40 extracted event rows](risks.csv). Three unadjusted P values were below 0.05. After adjustment these were 0.16 for European vomiting, 0.22 for unscheduled visits and 0.79 for diarrhea in the enzyme trial. None passed 0.05. The correction is exploratory and cannot repair selective reporting. The [UK sponsor breakdown](uk_rates.csv) reuses participants and includes overlapping totals. It stays separate.

[The US trial](README.md) provides information on access and adherence. We did not identify a long-term randomized switch comparison that met the functional requirements. Funding, prior treatment and allocation details remain uncertain where the available records did not specify them.
