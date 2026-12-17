# Did either ParticleGAN pick protect memory?

**Trazodone helped sleep in one short study.** We found no clear benefit for memory or everyday tasks. Celecoxib, another ParticleGAN pick, did not clearly reduce Alzheimer’s diagnoses.

![Trazodone improved sleep by 42.5 minutes per night in a two-week study, with no clear improvement in thinking or everyday function.](../../../docs/missing-reports.svg)

We recovered trials for two medicines that could change which model looks best in the lab. Both ParticleGAN runs picked trazodone. The first also picked celecoxib. In a two-week study, 30 people with Alzheimer’s and sleep problems slept about 43 minutes longer per night on trazodone than on placebo. The study was too short to judge whether decline slowed.

| Drug | What we can compare | What remains unanswered |
|---|---|---|
| Trazodone | [Sleep over two weeks](https://pubmed.ncbi.nlm.nih.gov/24495406/) increased by 42.5 minutes per night relative to placebo. No clear change in cognition or everyday function. An [agitation trial](https://pubmed.ncbi.nlm.nih.gov/11087767/) found no clear benefit at 16 weeks. | Does it preserve independence over time? Neither study establishes that. |
| Celecoxib | [New diagnoses](https://pubmed.ncbi.nlm.nih.gov/23562431/) in 48 of 726 vs 70 of 1,083 on placebo. Adjusted hazard ratio 1.03 (95% interval 0.72 to 1.50). | No convincing prevention effect. Median treatment lasted under 1.5 years during about 7 years of follow-up. |
| Atorvastatin | A [small trial](https://pubmed.ncbi.nlm.nih.gov/15883262/) had an early favorable test score at 6 months. The result was unclear by 12 months. The [larger study](https://pubmed.ncbi.nlm.nih.gov/20200346/) added the drug to donepezil. | No clear benefit in thinking or overall function at 72 weeks in the larger trial. |
| Simvastatin | [406 participants](https://pubmed.ncbi.nlm.nih.gov/21795660/) followed for 18 months. Cholesterol fell. | No evidence here that cognitive decline slowed. |

The [safety analysis](https://pubmed.ncbi.nlm.nih.gov/17111043/) of the prevention trial found more starts of blood pressure medicine on celecoxib. A separate [memory study](https://pubmed.ncbi.nlm.nih.gov/19038899/) may relate to two UCLA entries sharing a grant. We counted neither as an independent repeat. We already discussed [trazodone](../claims/README.md) and [the statins](../cell_checks/README.md). Linking those reports to these records adds no new patients to those studies.

Two of the 22 unresolved results in our model comparison gained clinical context. The first ParticleGAN list went from one to three medicines with a trial comparison in the main table. The repeat went from three to four. Trazodone is on both lists. Celecoxib already had a narrower measurement in an earlier table. Coverage is not accuracy. CellGemma picked both statins in one list.

Of 16 drugs awaiting lab work, [lorazepam](https://pubmed.ncbi.nlm.nih.gov/19573495/) had short memory testing in healthy adults. A difference by genetic risk after a dose cannot establish a treatment effect. [Lidocaine](https://clinicaltrials.gov/study/NCT05289804) appeared in a topical mixture in a nerve stimulation study. Neither gave a usable treatment comparison for our question.

## How much did this add?

| Step | Count |
|---|---:|
| Randomized records without a posted results table, including terminated studies | 1343 |
| At least one matched medicine name or alias | 115 |
| With a registry or PubMed link among those matches | 44 |
| Different papers linked automatically | 75 |
| Trial records chosen for a closer look, with or without links | 21 |
| With a usable comparison for this review | 6 |
| Of these, comparisons whose source we found outside the automatic links | 2 |
| Different medicines in the usable comparisons | 4 |
| Medicines with at least one comparison in our main tables | 55 → 57 |
| Of the 16 medicines on our lab test list, how many gained a usable comparison? | 0 |

The [selection plan](PLAN.md) and [review list](review_set.csv) preceded the new outcome extraction. We had already seen trial metadata and some familiar results. This targeted review can find missing evidence. It cannot estimate which model is most accurate. There are more matches than we reviewed. We treated trial results as clinical context only. A publication cannot fill a missing measurement of gene activity or cell growth.

We count a study once if we can identify the treatment and control, match the population to the question and compare an outcome at the same time. For bone health we also include bone density in postmenopausal women, separately from fracture prevention. In COPD we distinguish airflow and exercise measures from symptoms, flares and admissions. For Alzheimer’s we separate symptom relief from prevention and decline. A study can include several medicines or measure more than one outcome. Each record gets one label for the most relevant comparison. We kept mixtures, other patient groups, short drug-level tests, uncertain links and incomplete reports out of the count.

A first comparison means the drug was absent from the [earlier main tables](../active_comparisons/medicines.csv), including the most recent review of active treatments. We track narrower measurements separately. We do not imply that the paper, patients or result are new. Absence here means we could not verify a comparison within this search. These studies do not justify changing treatment.

## Check a decision

* [Every reviewed trial](trials.csv) includes the study link, group sizes where available, follow-up, harms, uncertainty and sources. [Decisions by drug](medicines.csv) distinguish aliases. [Coverage by list](coverage.csv) counts each medicine once per list. [Unresolved list differences](differences.csv) still need lab measurements.
* [Search log](directory.csv) · [Name matches](matches.csv) · [Automatic paper links](links.csv) · [Manual review](adjudication.csv) · [Checksums](SHA256SUMS)
* [ClinicalTrials.gov](https://clinicaltrials.gov/data-api/about-api) release 2026-12-17T10:00:07. See [query fields and filter](registry.py). One condition per search, 1,000 studies per page, following each next page token. The compressed archive keeps the search labels, study identifiers, dates, intervention names, result or derived publication IDs, PubMed accession links and input hashes. Search digests use sorted compact UTF-8 JSON with one final newline. Detail hashes use the same convention. PubMed digests cover the serialized XML record.
* We used the [existing name search](../other_trials/search.py) with known collisions removed. For every matched record we checked result and derived citations and searched PubMed by trial ID with the [secondary identifier field](https://pubmed.ncbi.nlm.nih.gov/help/#si). We verified the accession in the article, then checked the subset manually using registration numbers, sponsors, titles and study design. An automatic link can point to a methods paper or a secondary analysis. We kept those links separate from the article used.
* To replay offline, run these commands in this directory. The checks cover the stored search, trial counts, links, aliases and report. The clinical readings are manual inputs and need human review against the sources.

```sh
sha256sum -c SHA256SUMS
python3 -B compare.py --check
python3 -B -m unittest test_reports
```
