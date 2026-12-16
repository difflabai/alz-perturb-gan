# How we checked the groups

We used public, aggregate results from [ClinicalTrials.gov](https://clinicaltrials.gov/), processed **15 December 2026 at 10:00:05** (API v2, release 2.0.5). This analysis is a dated research snapshot. For current data and full wording, open the study links in [the guide](GUIDE.md). ClinicalTrials.gov does not endorse our analysis. [Terms](https://clinicaltrials.gov/terms-conditions) · [API](https://clinicaltrials.gov/data-api/api)

## What is new?

The [earlier search](../clinical_overlap/README.md) used exact disease links from Open Targets. We kept every included randomized parallel trial with results and added a separate condition search of ClinicalTrials.gov without a phase restriction. The search terms were COPD, Osteoporosis and Alzheimer Disease in the respective projects. Each used the same four filters in [fetch.py](fetch.py). This can find a study whose condition differs from the search term. A mention alone does not establish treatment, diagnosis or a benefit.

We matched full normalized names of medicines and listed ingredients to intervention names and other names, including combinations and supplements. We lowercased ASCII letters, changed runs of non-alphanumeric characters to spaces and matched whole phrases at least three characters long. We did not infer unlisted brands or chemical relatives. Salts, dose, devices, route, formulation and disease stage can limit a comparison. A study using an alternative spelling, no posted results or a different design may be missed. This is neither a systematic review nor a global inventory of treatments.

A reviewer checked the groups against the protocols, eligibility and posted records. For each link we recorded one comparison when possible, using the posted order to identify the outcome and its own group IDs. We preferred an active arm versus placebo, or the addition of the ingredient to matching treatment. Where several levels existed we recorded one illustration, not the best result. A count needs both groups to have numeric values for at least one common category and visit. For example, a primary measurement at baseline alone does not count. The [plan](PLAN.md) and roster were committed before fetching the additional results. This is exploratory. Known findings, previously linked results and protocols were already available.

* **Counted** means we identified a randomized comparison with the ingredient versus placebo or its addition to a common treatment, and found a measured outcome in both arms. It does not certify balanced follow-up, adequate size, appropriate analyses, exact exposure or clinical relevance. A comparison can be counted for availability and still be uninformative for the clinical goal. Each trial counts at most once per ingredient and project. Only one group pair is indexed even if multiple contrasts are possible.
* **Separate** includes continuation versus withdrawal after prior use. A valid active comparator can address a choice of treatments. We set it aside here because we cannot isolate one ingredient. Likewise we set aside changes in schedule, route or device, background treatment, different combinations, pooled arms, unclear assignments and missing results. The record can still contain useful evidence.
* **Population** is a short description of study entry. In COPD we also checked smoking in entry criteria for counted comparisons. Missing history is unknown. Current or former smoking in a protocol does not mean the effects were reported separately. No comparison here identifies an effect of cessation. In the memory search, clinical diagnoses and risk groups need not be biomarker-confirmed. In the bone search, low bone mass, established osteoporosis and treatment-related risk are different questions.
* **Harms** use the registry’s own event arms and denominators. These may differ from the primary analysis and follow-up period. Deaths or serious events are not necessarily caused by a drug. Never assume that the first event group matches the first measurement group. See the source for definitions and reporting periods. We did not infer safety.

## Files and changes to the source

| File | Contents |
| --- | --- |
| [search.csv](search.csv) | Study identifiers and SHA-256 for each retained protocol and the full condition search. Earlier-only study IDs carry a zero in the search column. |
| [matches.csv](matches.csv) | Frozen union. Earlier status, matched field, normalized term and flags for the first link to that medicine, the lab follow-up list and the focused review. |
| [review.csv](review.csv) | Human-readable classifications, populations, outcome positions and arm identifiers added during review. No model inferred patient outcomes. |
| [records.csv](records.csv) | Status, study dates, enrollment, age and sex criteria, outcome counts, current links and hashes of the aggregate result and eligibility fields. |
| [measures.csv](measures.csv) | All posted primary outcome entries plus any selected secondary. The outcome number is one-based across **all** outcomes. The group ID is local to that outcome. Rows separate sections, categories and arms. Empty cells preserve missing entries. Prefer the section count for that visit over the overall count. If it is missing, the overall analysis count may differ from the number observed at that visit. |
| [reported.csv](reported.csv) | Selected fields from study-supplied analyses. A leading equals sign was removed from p values. Read the source for adjustments, direction, comparisons, imputation, multiplicity and notes. An analysis may cover several arms or visits. Do not assign a p value to a pair by row order. |
| [harms.csv](harms.csv) | Affected people and denominators for serious events and deaths when available. Blank does not mean zero. |
| [comparisons.csv](comparisons.csv) and [medicines.csv](medicines.csv) | Combined decisions and counts. Missing names have no match in this inventory. |
| [coverage.csv](coverage.csv) | Overlap with all [frozen rankings](../../rounds/2026-12-15-products/picks.json). Models can pick the same drug. Only availability is scored. |

We exported selected fields, flattened nested data, joined by ID, added annotations and linked to the original records. We omit free-text comments and participant details, including the text of eligibility criteria. Outcome numbers, group labels and units are provided for lookup. Check the source for complete endpoint names, time windows, methods and any flagged measurement comments. No individual patient data are used. Drug-specific summaries are our own. We never add participant counts across studies or substitute a safety denominator for an efficacy denominator.

## Reproduce

From this folder with Python 3.10 or newer, replay the joins and checks without network access.

```sh
sha256sum -c SHA256SUMS
python3 -B trials.py --check
python3 -B -m unittest test_trials
```

To verify the full extraction, use a cache of the original release. The download step refuses a later timestamp with the snapshot option. A current search is possible by omitting that option and using a **new** empty directory. It does not silently revise the study list. Only the original release can reproduce all recorded bytes.

```sh
python3 -B fetch.py /path/to/empty-cache --snapshot
python3 -B trials.py --cache /path/to/empty-cache --check
```

The cache keeps condition protocols, earlier protocols and matched results in separate directories. Each source hash refers to the specified study fields returned by API v2, sorted JSON keys, compact separators, UTF-8 without ASCII escaping and a final newline. Freezing the returned studies guards against changes in indexing. The original JSON is not redistributed. A changed roster or new results call for a fresh review.
