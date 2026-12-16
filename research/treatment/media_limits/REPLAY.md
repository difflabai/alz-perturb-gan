# Replaying the binding check

The purpose is to distinguish medicines that need new measurements from those that could be reassessed if we knew what reached the cells. We know which lab pairs looked interesting. This is a retrospective sensitivity check, with no new scores fitted or cutoffs selected. The [plan](PLAN.md) sets out the assumptions. We added a check at every nonnegative blood limit after the external media showed some reversals.

## Blood and lab data

- [Sources](sources.csv) gives one row for each blood estimate, including secondary sources. The source and record point to the [first and second estimates](../extended/enrolled.csv), [identity recheck](../bounds/identity.csv), [product table](../bounds/products.csv), [clinical review](../bounds/clinical.csv) by file line including the header, [clinical studies](../clinical_levels/sources.csv) or [newer measurements](../exposure_gaps/thresholds.csv). Only active records drive the main comparison. A total alone can put an upper limit on the amount free. A bound at zero is a limiting case, never a measured zero.
- For a chosen condition `d`, a blood estimate with total `T` and free `F` maps to nominal lab limit `(1-d)F + dT`. This assumes a single class of nonsaturating binding sites. The timing and composition of the dish, binding to cells or plastic and tissue exposure can all break the equivalence. A weight of 0 gives the existing blood comparison. A weight of 1 allows the full total. We do not assume a given serum percentage is the correct weight. We keep each study’s total with its own free level. We inspect the union of source ranges, without filling the gaps between studies. The original report can be more conservative by using the entire span.
- [Every result](limits.csv) follows the recorded rule from [the original study](../repurpose/PROTOCOL.md). At each eligible ceiling take the highest measured level and the highest at or below half of it. Use every change point in the [24-hour measurements](../extended/concentrations.csv.gz). A reading at an upper boundary belongs to the next window. Check the original profile and the [ParticleGAN 0.18.1 comparison](../extended/signals.csv.gz) against the same [cutoff](../extended/summary.json). No new model training. Both methods use the same measured drug changes. A previous model rank is a different question.
- For the table of unresolved cases, first exclude drugs that lack two levels at least twofold apart anywhere. Only then ask about missing blood data or a pair beyond the highest total. A possible comparison can still have missing growth data. The most favorable available outcome prioritizes both checks met, then both gene targets with missing growth, a growth warning, and finally a failed gene test. All outcomes remain visible. Where the blood estimate is missing, we show only the unrestricted search. The two-plate column uses [counts of usable plates](../quality/levels.csv). It does not select a different pair. We also check every possible limit even when binding in the dish could exceed binding in blood. This still assumes the same free fraction across levels for that drug, and unchanged growth comparisons.
- [Selected windows](review.csv) shows every interval where at least one method meets the gene target twice and growth either meets the target or is missing, for each available source. An empty upper endpoint is open-ended. A `d` interval runs from the first possible crossing of the required higher level to the first point entirely above its window. The latter endpoint is excluded. Blank means even 1 does not reach that boundary. [Nine illustrative assumptions](dilution.csv) distinguish what happens for all and some estimates at each weight. A source-specific interval alone is insufficient to change the verdict.

## Independent check of the assumption

Use [external measurements](matrices.csv) once across the three diseases. [Tables S1, S2 and S4](https://doi.org/10.3390/toxics13060439) provide the matrix, structure, serum percentage and observed free-to-nominal ratio. We used the six media with matches in our [previous extraction](../common_levels/REPLAY.md). These come from different laboratories. Some are cell-free. The ratio can capture losses beyond protein binding.

For the [human blood data](human.csv), use the `Plasma` sheet from the post-review [supplement](https://doi.org/10.1093/database/baae063). Require human records with a positive mean at most one and an exact full parent key after the same chemical normalization. The compound label disclosed two S-warfarin rows with unspecified stereochemistry in the supplied SMILES. Exclude these, leaving 88 records. Use the within-medicine median across reported rows. Values come from varied studies and can contain unit errors. The source collections may share studies. We do not use these rows to update the screen.

Test the serum percentage as a proxy for `d` against three baselines on exactly the same observations. Hold out **all** records of each test medicine when finding other drugs’ median free fraction in that medium. For each method, average absolute log2 error within medicine, then average over medicines, then raise two to that power. This geometric mean error factor weights each medicine equally. A factor of one is exact. These small comparisons cannot establish method superiority.

| Plasma input | Medicines | Ratios | Below plasma | Everything free | Same as blood | Serum proxy | Other drugs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Measured means | 13 | 35 | 5 | 1.94 | 5.54 | 1.76 | 1.62 |
| Screen estimates for those same drugs | 13 | 35 | 6 | 1.94 | 4.25 | 1.51 | 1.62 |
| Screen estimates for all matches | 24 | 62 | 14 | 1.87 | 3.90 | 1.63 | 1.55 |

[Benchmark](benchmark.csv) · [Individual errors](errors.csv) · [Frozen inputs](SHA256SUMS)

## Run the checks

From this directory, Python 3.11 or newer can reproduce the complete analysis from the pinned files.

```sh
python3 -B limits.py --check
python3 -B validate_media.py --check
python3 -B -m unittest discover
```

To rebuild the common panel set LUNG, BONE and NEURON to the three project roots. Use the [same packages](../repurpose/requirements.txt) and openpyxl. Fetch the [workbook archive](https://pmc-oa-opendata.s3.amazonaws.com/PMC11269425.1/baae063_supp.zip), extract the post-review file, and run the extra checks. The script verifies the workbook digest. Omit `--check` to write the corresponding outputs. Review any changed source hashes before updating the manifest.

```sh
python3 -B human.py suppl_data/Krumpholz_et_al_fu_dataset_post_review.xlsx --check
python3 -B validate_media.py --collect --check
```
