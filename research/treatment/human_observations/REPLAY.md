# Reproduce the exposure checks

[Question and rules](https://github.com/difflabai/alz-perturb-gan/commit/a7a334c78b950ec43bfcd9e693136ccf1ae75def) · [Initial search](https://github.com/difflabai/alz-perturb-gan/commit/c95afd367dc757e41255267fea99360d9749ce0e) · [Earlier results and rules for all 593](https://github.com/difflabai/alz-perturb-gan/commit/0edf4fd757375c3957c5e9b48ca7100d6dfeeb87)

This retrospective coverage exercise reuses the original [24-hour drug measurements](../what_changes/PLAN.md). No model was retrained. We held the disease pattern from measured cells, the companion ParticleGAN pattern and the previous cutoffs fixed. We checked both directions separately. We did not count computer-generated samples, well repeats or the same drug in two searches as new people.

## Check from stored aggregates

Use Python 3.11 or newer in this directory. The commands below check existing files. The analysis scripts also accept `--write` for intentional regeneration.

```sh
sha256sum -c --quiet SHA256SUMS
python3 -B compare_bounds.py
python3 -B scenarios.py
python3 -B tissue.py
python3 -B overview.py
python3 -B -m unittest test_observations
(cd ../../.. && python3 -B research/build.py --check)
```

* [summary.csv](summary.csv) has one row per drug in this project. [samples.csv](samples.csv) retains distinct summaries across all three projects. The `source` column in [replay.csv.gz](replay.csv.gz) is the one-based data row in that file, excluding the header. Keep `view=profile` and `factor=1` for the original comparison. `use=study` and a `kind` containing `peak` selects reported, adjusted or calculated free peaks used in the within-study count. We ran the other cases separately including a half-level sensitivity. Empty means unknown. See [the exceptions](SAMPLES.md).
* [scenarios.py](scenarios.py) asks whether the reported group number covers two lab levels. The upper one is the highest tested at or below the limit. Pick the highest no more than half that for the lower one. A different blood estimate may select different readings. The [range check](ranges.csv) uses all intervening pairs, including pairs selected between reported numbers. A range across groups describes sensitivity. It is not a combined estimate or an interval of statistical confidence.
* [compare_bounds.py](compare_bounds.py) reconstructs the earlier [intervals](../what_changes/intervals.csv.gz) from the original assay records, validates their cutoffs and checks every larger possible peak. The first eligible interval starts at its upper lab level, includes that boundary and excludes the next. The final interval is open-ended. If we know the unbound peak is at least some amount and every pair from there up fails, a more exact peak above that amount cannot reveal a pass. A missing growth check on an otherwise positive comparison is not a failure. [Details](bounds.csv.gz) · [Totals](limits.csv)
* The group average of a measured quantity at a fixed time cannot exceed the average of each person’s maximum over that same time series. That bound requires the same people with the same weighting. It does not apply to a different cohort, a guessed free share or a confidence interval. The [original lower estimates](../parent_levels/current.csv) and [revisions](../active_parent/decisions.csv) are stress tests for this calculation, not known patient bounds. We tested them unchanged and halved. Neither a group mean nor a peak demonstrates sustained free drug at the target site.
* [uncertain.csv](uncertain.csv) retains the original blood and uncertain labels. These do not exhaust cases lacking a positive bound. Other reasons include a known maximum below the lab range. This is why the second registry search included every medicine.
* [tissue.py](tissue.py) joins all surviving [growth plans](../active_parent/plans.csv) by key, checks [the registry values](spinal.csv) against article summaries and calculates how many of the original pairs of lists differ on each drug. Start with [the eight numerical or ambiguous records](BRAIN.md). Nondetections are left blank.

## Verify the underlying registry and database

Use the three repositories at this analysis or copies containing the same dependencies. Set `LUNG`, `BONE` and `NEURON` to their roots. Set `CHDB` to the unpacked [ChEMBL 37 SQLite file](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/chembl_37_sqlite.tar.gz). The downloaded archive SHA-256 is `33c203740555f96067710cdfc1c3c55d890660e5908ec5cbf5817492c290d281`. Adapted chemical identity, molecular weight and annotation records are from [ChEMBL 37, EMBL-EBI](https://www.ebi.ac.uk/chembl/) under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The same license applies to those adapted data.

```sh
python3 -B annotation.py "$CHDB" "$LUNG" "$BONE" "$NEURON"
python3 -B archive.py "$REGISTRY"
python3 -B expand.py "$REGISTRY"
python3 -B observations.py "$REGISTRY" "$CHDB" "$LUNG" "$BONE" "$NEURON"
```

`REGISTRY` is the ClinicalTrials.gov API 2.0.5 snapshot stamped 2026-12-16T10:00:05. [Query hashes](extended_queries.csv) and [trial hashes](extended_links.csv.gz) identify the files. The raw cache is not part of this repository. To start a new collection, use `python3 -B registry_search.py "$NEW_DIRECTORY" --table all_drugs.csv`. A new registry release needs its own review and cannot verify the old snapshot. The drug names and the docetaxel exception are in the query code. Whole-study matching can return a drug in a background group or another compound entirely. We reviewed free drug and tissue matches by outcome ID, including descriptions and nested classes. [expand.py](expand.py) records the expanded unit pattern and overrides for specific outcomes. [exclusions.csv](exclusions.csv) covers the remaining flagged records in those trials. Peak titles alone remain leads. The search does not guarantee complete retrieval.

The [regulatory review](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2012/203388Orig1s000ClinPharmR.pdf) used for vismodegib has SHA-256 `751baf2fa5cc0380b280e22b9c474487a06eaa0d3b1c9d242703f194d27a46fe`. We transcribed tables 5 and 6 on PDF pages 31 and 33. We used [the exact parent masses](mass.csv) for conversions. Nanograms per milliliter divided by grams per mole yields micromoles per liter. For a reported concentration in micromoles per liter we use the value directly.
