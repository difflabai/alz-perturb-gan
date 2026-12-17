# Check the missing tests

We set out [the plan](https://github.com/difflabai/alz-perturb-gan/commit/277acea2e66087acdbe9d59b831cbe3fcd1683f7) after the prior results were public. This is a reanalysis. No model was refitted. We used the original [individual-well thresholds](../individual_wells/cutoffs.csv) for observed and ParticleGAN 0.18.1 disease patterns, exactly as in the [equal-plate analysis](../equal_repeats/plates.py). We used the [published 33 lists](../../rounds/2026-12-15-products/picks.json).

Run in this directory with Python 3.11, pandas 1.5.3 and NumPy 1.26.4.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c --quiet INPUT.sha256
sha256sum -c --quiet SHA256SUMS
python3 -B fixed.py --check
python3 -B replay.py --check
python3 -B lookup.py --check
python3 -B -m unittest test_split
python3 -B ../../build.py --check
```

## What the tables measure

* [Medicines](medicines.csv) keeps the earlier study-dependent result separate where applicable. [Costs](costs.csv) counts only unresolved drugs. A drug with an identity hold or no positive lower estimate has no numeric cost. Each of two levels requires at least two plates. If only one level is present, keep it as the higher and consider a lower partner that could in principle be measured. Two distinct levels must differ at least twofold. Coverage cost is the sum of missing plate readings. It excludes setup, controls, growth tests, clinical evidence and safety checks. The stricter two-project test verifies project membership. It does not guarantee distinct labs or donors.
* A planned pair must include both levels at exactly the same values to count as unchanged. We checked overlap with **any** strongly negative level in the same drug. None of the separate retained plans uses such a level. We also checked all pairs of already measured levels and whether every possible measured high level has a firm miss. The upper and lower estimates come from the original parent table. Confirmed misses here describe a hypothetical fixed test only.
* [List differences](differences.csv.gz) cancel common drugs before bounding the difference in hit counts. The lower limit is minus the remaining unresolved choices unique to the right list. The upper is the number unique to the left. Prior misses are held fixed. A zero difference across every completion is a guaranteed tie for that comparison. It can occur even if neither hit total is known. These bounds have no probability interpretation.
* [Plate orders](orders.csv.gz) enumerate unordered sets of initial and subsequent plates without overlap. For n readings, m misses of both cutoffs and h hits of both, the count with a initial misses followed by b hits is choose(m,a) × choose(h,b). All opportunities total choose(n,a) × choose(n−a,b). We also check positive readings on the direct score alone. Cross-project comparisons require each set to come from a different project, with no project shared between sets.
* [Replay](replay.csv) gives each drug equal weight in a group, then each of its eligible levels equal weight. The conditional rate divides the resulting fraction of orders that reverse by the fraction with initial misses. The number of medicines capable of a reversal in some ordering is a different quantity. We can check two early and two later readings only when a level has at least four plates. Early guesses use plate scores alone, with no access to the remaining plates or combined score. The recommendation requires the combined scores as well. Results at 10 µM can be far above exposure in people.

## Historical releases

Use the four metadata files from [the GEO archives](../paired_cells/REPLAY.md). Put them in a folder called LEGACY and run `python3 -B history.py "$LEGACY" --check`. The SHA-256 checksums are in the script. It requires an exact full structure and a 24-hour record. For GSE92742 we use the explicit positive numeric micromolar field. Nominal labels can be rounded or in nanomolar units. For GSE70138 we have only the nominal field. We keep the same full instance ID, chemical ID, plate and well requirement against the [current source](../quality/wells.csv.gz). An unmatched old record receives no new passing measurement. Every in-range level in [the legacy audit](legacy.csv.gz) for a still-incomplete drug already had a usable modern reading.
