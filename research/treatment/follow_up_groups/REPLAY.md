# Replay the follow-up

The saved comparisons are aggregate statistics. Review the [original design and limits](PLAN.md) and [data-use requirements](https://meps.ahrq.gov/mepsweb/data_stats/download_data/pufs/h248a/h248adoc.shtml). Do not attempt to identify anyone. Keep the MEPS cache outside the repository. Do not link people to another data source. We used the public internal keys to join files within a survey panel. All numbers below ten in participant count fields are suppressed. Effective sizes measure how concentrated the weights are, not how many individual records we found.

## Public files

The [prior source manifest](../daily_function/sources.csv) pins the fixed-width archives and layouts. The [previous independent reader](../daily_function/verify.py) and [alternate formats](../daily_function/alternate.csv) verify the original fields. [New checks](verified.csv) compare the additional variables and keys with official SAS or Stata files using ReadStat. The 2013 generic-name [correction](correction.csv) changed 124 of 103,913 names in the two rounds examined. We checked every name for membership and checked the number of distinct medicines per person. Neither [changed](correction_check.csv).

The year-one grouping is by purchase. Changes in cognitive limitations and need for help use interview responses. A response of 1 counts as yes, 2 as no. An unknown response stays missing. The celecoxib comparison with naproxen intentionally reuses the earlier participants. A new indicator for the additional medicine group can affect their weights.

Use Python 3.11, NumPy, pandas, SciPy and pyreadstat. Point MEPS to a private folder, then run in this directory. Omit the download flags for offline verification. The check scripts read and compare existing files by default. The raw-file download step can be run once for all three projects. Keep the same cache between projects. A source that changes its hash requires an explicit review.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c SHA256SUMS
python3 -B baseline.py "$MEPS" --download
python3 -B correction.py "$MEPS" --download
python3 -B validate.py "$MEPS" --download
python3 -B effects.py "$MEPS"
python3 -B sensitivity.py "$MEPS"
python3 -B -m unittest test_groups
```

## Table fields

* `groups.csv` counts exposed people at entry. The largest single drug is chosen on that count. A person can appear in more than one comparison. Never sum participants across rows.
* `results.csv` compares the first drug with each named option and with the declared group. `first_n` and `second_n` count usable follow-up. `first_events` and `second_events` count people in that analysis. `unadjusted` uses survey weights only. `difference`, `low` and `high` are the adjusted difference and individual 95% interval in percentage points. `holm` adjusts for all planned primary comparisons in this project, treating unavailable tests as p = 1. `follow` flags a research priority only when every required check passes.
* `checks.csv` keeps the same risk groups except for the named restrictions or new outcome. For an omitted drug, the label names the removed component of the original group. We do not interpret a test as available merely because a bigger group has data. If the main test is ineligible from the outset we skip additional individual comparisons. An inconclusive secondary comparison cannot establish a main result.
* We fit the [earlier survey model](../survey_exams/exams.py) to balance measured characteristics. It estimates which people are comparable across treatments. We add no generated people. `weighting.csv` uses the full model, simpler checks and limits on large weights. The effective number of events is the sum of weights among event-positive people squared, divided by the sum of their squared weights. `sensitivity.csv` covers whole starting years and selected cluster checks for the strongest or conflicting differences. Neither sensitivity table was part of the decision rule.
