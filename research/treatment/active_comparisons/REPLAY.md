# Recheck the comparisons

Use Python 3.11 or later. The [plan](PLAN.md) and [outcome positions](selection.csv) precede the new extraction. The population flags are provisional. The [manual review](review.csv) records who was eligible, what the treatments were and the reason to limit each conclusion.

```sh
python3 -B compare.py --check
python3 -B -m unittest test_comparisons
sha256sum -c SHA256SUMS
python3 -B ../../build.py --check
```

The tests read only local files. Run from this directory. Building the whole site also requires the project dependencies. To update the derived CSV files after a reviewed change, run `python3 -B compare.py` and then `python3 -B ../../build.py`. Never overwrite the original selection to fix a missing value.

## Sources and identifiers

[ClinicalTrials.gov](https://clinicaltrials.gov/) provided aggregate results through API v2 on the release stamped `2026-12-17T10:00:07`. The trial number and last update must match the earlier directory. [Archive](registry.json.gz) holds the selected outcomes, all their groups, reported analyses, study details, flow and the adverse-event group totals. No individual records. It includes SHA-256 digests for the protocol, results and eligibility downloads in the format written by [fetch.py](../direct_trials/fetch.py). Recheck a matching local snapshot with `python3 -B archive.py /path/to/release --check`. Optionally add `--fetch` while the identical release is served. A later release will deliberately stop. A clinical registry link can show a later update.

* [Trials](trials.csv) lists each study once. Use the study link to see full eligibility and the protocol. The zero-based index identifies a reported outcome. Registry titles, group labels and units are retained for traceability. A treatment can appear at several doses, in a combination or beside other active treatments. Only the originally flagged medicine IDs earn coverage. The earlier searches do not represent all trials ever conducted.
* [Values](values.csv) uses the study number, outcome index, row and group together. Row numbers are class and category positions starting at zero. The count is the nearest available denominator. Check `n_source`. Some older tables only report visit-specific counts inside row labels. We take them in group order when all groups are present and aligned. An outcome-level total can exceed the number actually measured at a visit. Rows can include baseline, subgroups, withdrawal, repeated periods and missing cells. Do not add them. Original conflicting units remain visible in the raw file.
* [Analyses](analyses.csv) retains the registry’s reported comparisons, including within-group analyses, shared arms and tests with no effect size. The raw event differences, where available, use first group minus second in percentage points with independent Wilson scores combined by Newcombe’s method. They are descriptive, unadjusted and uncorrected for multiple comparisons. They cannot replace a trial’s primary analysis. We never reconstruct events from percentages.
* [Flow](flow.csv) and [serious events](serious.csv) keep separate group IDs and denominators. Compare by treatments and time periods, never by row position. Safety can combine treatment periods or cover a different subset. An empty cell is unknown. A zero is reported. Counts of people and counts of events are different.
* [Medicines](medicines.csv) keeps the previous lab result and list memberships. Earlier coverage uses the prior main `after` count. The sensitivity check also allows `including_domains`. We require a pair of values on the selected outcome for other populations and list them for inspection only. Those rows do not count as new disease-specific evidence. One record can count for multiple medicines. Different registry numbers are not proof that participants are independent. We do not pool patients or treat papers as extra trials.
* `Single` means a direct comparison of separate drugs. Routes, devices or schedules can still differ. `Combination` changes multiple ingredients. `Add-on` compares drugs on a common background. `Strategy` may involve a variable comparator or optional therapy. `Mixed` contains single and combination arms. `Sequence` compares the order of two treatments.

The model lists are fixed. No AI prediction was used to invent a patient result.
