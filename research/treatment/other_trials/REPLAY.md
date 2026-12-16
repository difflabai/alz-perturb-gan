# Reproduce the wider trial search

[Results](README.md) · [What we decided before downloading numbers](PLAN.md) · [Frozen selection](https://github.com/difflabai/alz-perturb-gan/tree/4a6b7dbbb0a820d928fd43433b6fc36146e6547e/research/treatment/other_trials)

## Quick check with the public files

Run from this directory in a checkout with Python 3.11. The first four commands use only the standard library. The last checks the saved bytes on disk.

```sh
python3 -B freeze.py --check
python3 -B compare.py --check
python3 -B audit.py --check
python3 -B test_comparisons.py
sha256sum -c SHA256SUMS
```

The [ClinicalTrials.gov API](https://clinicaltrials.gov/data-api/api) returned version 2.0.5, dataTimestamp `2026-12-15T10:00:05`. All three projects used this snapshot. [Terms](https://clinicaltrials.gov/terms-conditions) · [Results definitions](https://clinicaltrials.gov/policy/results-definitions). The registry does not endorse this analysis.

## Drug names in a new search

The [name check](../available_peaks/REPLAY.md) found 0 matches in this project involving aliases that also point to a different parent drug. None reached the outcome or safety review. With `--check`, search.py and labels.py replay the archived names. New runs hold the conflicting aliases out. From the adjacent available_peaks directory run `python3 -B replay_names.py --cache "$CACHE" --check` to verify the revised search in a temporary directory. Regenerate the [collision list](../available_peaks/collisions.csv) with collisions.py if the drug catalogue or alias list changes.

## Audit from source

For a fresh search use an empty cache directory. The upstream service changes, so replay of the exact numbers requires the saved snapshot. A new snapshot requires a new freeze and review. Never overwrite the decisions here to force a match. Use the [Open Targets 26.09 drug catalogue](https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.09/output/drug_molecule/) for ChEMBL names. Only the catalogue step needs pandas and a Parquet reader. The script checks the file digest.

```sh
python3 names.py "$TARGETS/drug_molecule/00000000.parquet" --check
python3 protocols.py "$CACHE"
python3 search.py "$CACHE" --check
python3 protocols.py "$CACHE" --labels
python3 labels.py "$CACHE" --check
python3 freeze.py --check
python3 retrieve.py "$CACHE"
python3 extract_results.py "$CACHE" --check
python3 compare.py --check
python3 audit.py --check
```

For offline replay with the original cache skip both `protocols.py` calls and `retrieve.py`. Those commands contact the registry. The records include hashes of the fields used. The individual reviews require judgment and can be challenged independently.

## What each file measures

* **Search.** [aliases.csv](aliases.csv) gives names with source identifiers. Protocols and links are in `protocols.csv.gz` and `links.csv.gz`. The original title hits are in `titles.csv.gz`. The label pass stores the 40,812 row index, candidate links and posted titles in `index.csv.gz`, `groups.csv.gz` and `outcomes.csv.gz`. A name or title match can be wrong. [known.csv](known.csv) includes all old links. Restrict to `comparison=1` to assess recovery.
* **Review.** Every [selected link](frozen.csv) has a decision in [review.csv](review.csv), [event_review.csv](event_review.csv) or both. The key is registry ID plus chemical parent within a project. Entries such as `3-OG000-OG001` mean the third outcome in the registry, first specified group with the ingredient and second without. The safety group identifiers start with EG and can have a different order. [Participant flow labels](flow.csv) use FG. Never join on position across modules.
* **Source evidence.** `records.csv.gz` holds trial metadata, dates and source hashes. For trials in the title search, `questions.csv.gz` retains all primary measures and the matching secondary measures. `values.csv.gz` and `contrasts.csv.gz` preserve the selected and primary results and the investigators’ analyses. Read the original record for eligibility, units, reasons for attrition and detailed methods. A tag for adults can include children. [safety.csv](safety.csv) records all serious event and death totals as reported. [serious.csv](serious.csv) preserves matching terms for the separate event search.
* **Group pairs.** In `pairs.csv.gz` use only `role=one ingredient` and `status=paired` for coverage. Visits, arms, participants, categories and subgroups can overlap. Never add them. `analyses_for_groups` points to analyses for that pair of groups and outcome. These may concern different time points. A mean from each group does not recreate a treatment effect from an adjusted model.
* **Sample sizes.** `with_outcome_n` and `control_outcome_n` describe the whole outcome. They may count people whose last observation was carried forward. Use the section fields for a specific visit when present. [counts.py](counts.py) also reads counts embedded in reviewed labels. `n_source` flags whether the treatment order is explicit or inferred from the group numbers. The latter remain provisional. Empty detail counts mean that we cannot give a visit-specific count. Never use an outcome total as a visit count by default or as a weight.
* **Consistency checks.** [analysis_checks.csv](analysis_checks.csv) links investigators’ two-group analyses. We checked the sign of numeric difference estimates only for one row and one analysis per group pair or an explicitly matched subgroup and week. For differences with numeric two-sided 95% intervals and numeric p-values, we compared whether the interval crossed zero and whether p fell below 0.05. Boundaries, multiplicity, rounding, adjustment, subtraction order and different populations complicate both diagnostics. No re-testing or selection for significance.
* **Safety.** [event_pairs.csv](event_pairs.csv) includes an explicit missing-term row when neither group has a matching term in the posted table. Compare affected people with denominators for that exact term. Check the notes for definition, reporting period, competing mortality and limitations. Do not infer event-free participants from a missing term, add different fracture sites or count incident reports as people.
* **Coverage.** [medicines.csv](medicines.csv) is one row per medicine with trial IDs. [coverage.csv](coverage.csv) counts medicines per list. `prior` comes from the [earlier comparison ledger](../direct_trials/comparisons.csv). `additional` counts medicines with a usable comparison found here. `first` counts those without a prior comparison. `combined` is the union. `primary` indicates at least one matching primary measure in this pass. `followup` tracks later follow-up by original assignment separately. `reported_terms` counts medicines with explicit safety counts in both groups. Study totals, participant totals, drug totals and numbers of results are different units.

## Cross-project checks

The three projects reviewed 946 new study–medicine links across 689 trials with 1,928 matching posted titles. An additional safety search reviewed 322 links in 147 trials. Seven trial IDs appear in both sets. There are **829 distinct registry IDs**. The counts include overlap with earlier records for other medicines. The title search found 221 usable assignment comparisons at the study–medicine–project level, 219 after merging identical study–medicine links, 211 distinct studies and 86 distinct medicines. None of those counts is a number of independent replications.

Across the 711 gaps in lab data, the number of medicines with a comparison of any kind in these two outcome searches rose from **37 to 83**. The 46 additions cover 44 distinct medicines. Sirolimus and sunitinib each appear twice. This tells us which reports we can consult. It does not validate a drug or a ranking rule.

The files preserve 1,495 rows for the selected groups. We set aside 77 baseline or pretreatment rows, 19 later observations, 36 with unavailable values, 15 with disputed group labels and three with other reporting conflicts. Of the 1,345 usable rows, two are from follow-up by original assignment. For 156 rows the registry supplied section counts, 23 had counts with explicit order in the text, 164 had counts with inferred order and 1,002 had only outcome totals. In 307 of the 343 with more detailed counts at least one count differed from the overall one.

We linked 510 reported analyses, including checks on withheld rows. Of 263 direction checks, 244 agreed, four included a zero and 15 differed. Eleven of the differences came from [one disputed spine table](https://github.com/difflabai/osteoporosis-perturb-gan/blob/main/research/treatment/other_trials/SOURCE_CHECKS.md). In two [progesterone comparisons](https://clinicaltrials.gov/study/NCT02685072?tab=results) the reported estimate appears to subtract in the opposite order. The [riociguat](https://clinicaltrials.gov/study/NCT02283762?tab=results) result used an adjusted model. We set aside [one tuberculosis result](https://clinicaltrials.gov/study/NCT04930744?tab=results) where the uncertainty measures disagree. Of 239 interval checks, 232 agreed, five were at a boundary and two need context. The second is a [closed testing procedure](https://clinicaltrials.gov/study/NCT00514683?tab=results), where adjustment for multiple tests can explain a difference. A passed check does not rule out a shared error.
