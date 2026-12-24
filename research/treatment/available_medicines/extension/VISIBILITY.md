# How much would a posted-results search miss?

[Wider review](README.md) · [Selection](PLAN.md) · [Visibility question](COVERAGE.md) · [Registry history](history/README.md) · [First review methods](../METHODS.md)

**Nearly half the older completed product trials with relevant protocol titles had no results posted on ClinicalTrials.gov.** Some have informative papers. Some linked papers concern other endpoints or entirely different trials. There is no defensible way to turn the missing records into a success or failure count.

## Starting with the same registrations

Using the [22 December 2026 snapshot](../tables/version.json), the [first review](../SCOPE.md) required posted results. The four overlapping searches found 1,661 different randomized interventional registrations. Of 1,226 with a drug, biologic or dietary supplement, 354 had a possible outcome match. We [accounted for 79](../panel.csv) on the original name list.

**The other 275** were inspected by intervention and assigned a [search category](map.csv). The [decision log](review.csv) records each ID and a link. Category describes how we reviewed an intervention, independently of approval or eligibility.

| Category | Records | Follow-up |
|---|---:|---|
| Named medicines outside the original panel | 24 | Extracted 11 |
| Nutrients and supplements | 12 | Extracted 11 |
| Special routes, care strategies or populations | 12 | Extracted two intranasal insulin comparisons and the nicotine patch trial |
| Examined in the first review | 5 | Kept the earlier results |
| Biologics or vaccines | 72 | Classified |
| Inhaled therapy | 51 | Classified |
| Bone treatments | 15 | Classified |
| Memantine or rivastigmine | 8 | Classified |
| Other investigational or product-specific interventions | 76 | Classified |

The [14 exclusions](excluded.tsv) cover all other named medicine or nutrient records. Classification alone leaves open the possibility of missed benefits. We did not grade every product. In particular, some named drugs had already been covered in earlier project research. The questions here prioritize affordable and overlooked options.

**25 additional registrations** supply [29 comparisons](groups.tsv), [57 selected outcomes](outcomes.tsv) and 87 additional safety or flow rows in the [registry extraction](records.csv). This includes the older attention endpoint added after the [protocol check](history/README.md). We retained 91 comparisons of counts of people and [23 additional contrasts from reports](supplement.csv). Together with the first extraction this makes **68 distinct index registrations, 75 treatment comparisons, 397 registry rows and 331 calculated risk differences**. These overlap. One registration can contribute several doses or time points, and one control can appear in several contrasts. There are also papers outside the index registrations. None of these numbers counts independent replications.

[Extraction code](../expanded.py) checks the active and comparator titles independently in each module and uses the published protocol and results fingerprints from the first search. Some trials change group order from one outcome to another. The three week-24 DAD comparisons in [one registration](https://clinicaltrials.gov/study/NCT00428090?tab=results) give visit-specific denominators only in a heading. We used those. A reported overall sample can still differ from the observed sample at the visit, especially for model-based estimates. A blank mortality or withdrawal entry is unknown. Noncompletion has many causes. We kept repeated events, means and rates apart from people with an event.

## Removing the posted-results condition

We repeated the four condition searches at the same API timestamp with the same allocation and study type. The [7,802 unique IDs](protocols.csv) contain exactly the 1,661 posted IDs with matching query membership. To compare like with like we used **current protocol titles** on both sides, including primary and secondary fields. These are different from titles in the posted outcomes. A title hit can describe a scale, planned outcome or coexisting disease without providing the target event.

| Selection | Unique records | Results posted | No results posted |
|---|---:|---:|---:|
| Completed product study with actual primary completion through November 2024 | 2,408 | 1,036 | 1,372 |
| Also a relevant protocol title | 496 | 262 | 234 |
| Relevant primary title | 165 | 88 | 77 |
| Relevant title and original name hit | 124 | 64 | 60 |
| Relevant title and either name list | 164 | 91 | 73 |
| Separately, terminated product study in the same date window | 276 | 153 | 123 |

The cutoff allows over two years for results to appear. It does not define a legal deadline. The [disease counts](coverage.csv) overlap. The [repeated search](../coverage_check.py) used 17 extra terms or families after seeing possible gaps. We inspected intervention names among the 234, including all 73 in the expanded term subset, and titles of linked reports. We selected examples for detailed checking. This is a retrospective search with incomplete coverage of unregistered, early, non-English and unpublished evidence.

### When were the records submitted?

We compared first submission with the recorded start and actual primary completion [for all 496](timing.csv). If only a month is available and it contains the submission date, the order is ambiguous. Submission is distinct from public posting. Neither date proves when the protocol was written or data were reviewed.

| Timing | No results posted | Results posted |
|---|---:|---:|
| First submitted by start | 81 | 150 |
| Same month, order unknown | 23 | 38 |
| After start | 130 | 74 |
| After primary completion | 47/234 | 11/262 |
| After primary completion among trials completing before 2008 | 34/65 | 3/10 |
| After primary completion among trials completing in 2008 or later | 13/169 | 8/252 |

The last three rows include a subset of late starts. The apparent timing difference is much smaller in newer studies. The era split is descriptive. Requirements and common practices changed over time. An absence from the results tab, a late entry or an outcome change cannot diagnose misconduct. For 79 chosen trials we also checked [archived primary fields, protocol amendments and trial documents](history/README.md).

### What did the missing records point to?

Among the 234, **114** had at least one results or derived PubMed link. For the posted set the figure was 180/262. The [link inventory](citations.csv) contains 13 results links and 180 derived links among the unposted registrations. These point to 176 distinct papers, 174 with an abstract. PubMed classified 125 as randomized controlled trials. We checked for the exact NCT identifier in the indexed title or abstract. At least one paper matched this way for **88** registrations. Of these, 70 had at least one matching paper also tagged as randomized. This tests linkage, not whether the paper answers the clinical question. An absent ID in the abstract cannot disprove a match.

* [HORIZON](https://clinicaltrials.gov/study/NCT00046254) links to a [hip fracture trial report](https://pubmed.ncbi.nlm.nih.gov/17878149/) despite having no registry result table at the snapshot.
* [HIACE](https://clinicaltrials.gov/study/NCT01136239) has a spelling variant that escapes the targeted name list. The [article](https://pubmed.ncbi.nlm.nih.gov/23348146/) helps evaluate the [acetylcysteine question](FLARES.md).
* A [saffron registration](https://clinicaltrials.gov/study/NCT04436614) links to a [different 35-person comparison](https://pubmed.ncbi.nlm.nih.gov/27472878/) published before the registered study began.
* A [three-arm comparison](https://clinicaltrials.gov/study/NCT02982603) has no such result link. We found a [likely matching report and a correction](PREVENTION.md) by searching independently. The report itself gives no NCT ID.

## Corrections, exposure and calculations

We added [63 selected reports](papers.csv) to the previous 59. [PubMed and Crossref metadata](../papers.py) flag 11 of the new ones. The flags include corrections, a version update and a summary for patients. See [the checks on fractures](FRACTURES.md), [function](FUNCTION.md), [prevention](PREVENTION.md) and [flare-ups](FLARES.md). The STARR2 notice and the [Nebraska cancer paper’s erratum](https://doi.org/10.1093/ajcn/87.3.794) remain unresolved here. We drew no positive treatment conclusion from either.

There are 33 papers common to the 176 linked papers and the combined 122 selected reports. For these **265 distinct PMIDs** the [original DOI or PMID checks](../notices.py) found no direct match to the same [74,926-entry Retraction Watch file](https://gitlab.com/crossref/retraction-watch-data/-/tree/067a3c4832d22af35b7700c5eea60499e6df102d). [Selected report counts](notices.csv) · [Linked report counts](citation_notices.csv). This comparison misses many corrections. It cannot establish data quality, independence or authenticity.

* [39 selected rows](numeric.csv) from 13 source documents allow direct checks of count, scale or test-statistic discrepancies. The [selectors](numeric.tsv) use zero-based rows and columns including headers. A slash separates cells. A vertical bar separates numbers within a cell, including labels such as the 761 in EGb 761. A compacted degrees-of-freedom label in an F column is separate from the final number, the statistic.
* [Absolute risks](../counts.py) use independent arms, unadjusted percentage-point differences and 95% Newcombe intervals. [Sensitivity analyses](../sensitivity.py) distinguish unknown patient overlap, unknown follow-up, alternate case definitions and sampling uncertainty. [Additional checks](../consistency.py) state the assumptions needed for ordinary ANOVA, Wald intervals or unknown change correlations. A disagreement can reflect different estimands. There is no multiplicity adjustment across this retrospective search.
* [Products](PRODUCTS.md) includes 18 additional forms. Of 137 US priced package codes in this pass, 102 linked to the directory under the specified rules. The selected form in each US row also has a label check. Ten [supplement labels](supplements.csv) give 15 ingredient declarations. A component can already be inside a listed mixture. Do not add those quantities together. Label claims cannot establish measured content, exposure or shelf stock.

## Replay

From the root of the branch, these checks require only Python 3.11 and the files in Git.

```sh
cd research/treatment/available_medicines
python3 -S verify.py
python3 -S verify_extension.py
python3 -S -m unittest -q test_medicines test_extension
```

This checks both table manifests and the [history manifest](history/SHA256SUMS), repeats the classification and calculations and tests the joins, denominators, units and links between identifiers. It does not retrieve source files. The [independent calculation](../independent.py) uses Statsmodels, NumPy, SciPy and pandas. In addition to the counted risks, it checks the repeated-threshold calculations, two functional contrasts, two four-group tests and two bone density comparisons.

For source replay, start from the environment, original registry and market inputs in [the first methods](../METHODS.md). Use the same `py` and `work` shell variables. We used SciPy 1.16.0 and Beautiful Soup 4.15.0. The original archive is dated. The first two downloads below refuse to replace the original registry date with a later one. With an existing cache, skip all retrieval and use only the last three commands.

```sh
"$py" -m pip install beautifulsoup4 scipy
mkdir -p "$work/extra"
"$py" coverage_check.py --cache "$work/expanded" --tables "$work/extra" --download
"$py" linkage.py --cache "$work/expanded" --tables "$work/extra" --download
"$py" citations.py --cache "$work/papers" --tables "$work/extra" --download
"$py" expanded.py --cache "$work/trials" --tables "$work/extra"
"$py" papers.py --cache "$work/papers" --extension --tables "$work/extra" --download
"$py" notices.py --cache "$work/papers" --tables "$work/extra"
"$py" documents.py --cache "$work/papers" --extension --tables "$work/extra"
"$py" market.py --source "$work/sources" --extension --tables "$work/extra"
"$py" labels.py --cache "$work/labels" --tables "$work/extra"
"$py" products.py --cache "$work/dsld" --tables "$work/extra" --download
"$py" archive_check.py --cache "$work" --download
"$py" verify_extension.py --cache "$work"
"$py" independent.py --extension --source "$work/sources"
"$py" independent.py --source "$work/sources"
```

The archive check can also be replayed on its own with an empty working directory and the optional packages. It uses the recorded links, with pauses between requests. It rejects a redirect to a different capture. The 79 modern records in the history subset include ten outside the 1,672 saved for the original screening work. The [published checksums](SHA256SUMS) cover tables, lookup choices and hashes of the two private registry projections. Public references permit inspection. Changing servers, record amendments and missing historical material can prevent a fresh download. No original patient records, trial transcripts, article texts or model files are included.
