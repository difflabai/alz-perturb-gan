# Do both labs cover the same amount of time?

**Only in a broad sense.** We can still compare 13 proposed experiments with two labs if we accept readings taken about 15 to 24 hours after adding the drug. If we insist on the same energy test in that window, only nevirapine in COPD has enough measurements. Its sample documentation also falls short of the stronger check.

We took the time label in the archive too literally. Its summary described all 42 tests as measuring ATP, an energy source for cells, at 24 hours. One failed our control check. For the other 41 we looked up the methods by name. One [used just one hour](https://pmc.ncbi.nlm.nih.gov/articles/PMC4286281/). Several measured [live-cell enzyme activity](https://www.promega.com/resources/protocols/technical-bulletins/101/celltiter-fluor-cell-viability-assay-protocol/) instead of ATP. This changes what we can claim about the [earlier comparison](../outside_growth/README.md).

## What survives?

Each plan needs two concentrations and at least three shared cell lines in the second lab. We kept the original concentrations and sample requirements. The first lab measured growth. The second lab provides a separate check for loss of cell health. The first column below counts the lab tests themselves.

| Second lab tests included | COPD plans | Bone plans | Memory plans | Existing predictions we could check | Cell warnings |
|---|---:|---:|---:|---:|---:|
| 41 with usable controls | 6 | 0 | 7 | 659 | 1 |
| 40 after dropping the one-hour test | 6 | 0 | 7 | 659 | 1 |
| 20 with roughly 15 to 24 hours documented | 6 | 0 | 7 | 623 | 1 |
| 10 in that window with explicit CellTiter-Glo | 1 | 0 | 0 | 273 | 0 |
| 0 confirmed at exactly 24 hours | 0 | 0 | 0 | 0 | Unknown |

The 13 plans concern 11 distinct medicines. Of the 13, five COPD and six Alzheimer’s plans had stronger sample records. None of those 11 plans could satisfy the longer ATP-only restriction. None of the plans with enough shared lines had a median drop over 20 points at either concentration. The number of patients studied here is zero.

The last two columns cover a **separate** comparison with [held predictions](../outside_growth/predictions_100.csv.gz) across all three searches, counting 99 drugs once each at every eligible concentration. The same predictions appear in all three repositories. Within the earlier blood estimate, 324, 324, 309, 142 and zero levels could be checked in order. There were no warnings among the measured ones.

**The one warning switched drugs.** Seven of 44 methods had thioguanine in their top ten under the original rule. None picked up the azacitidine warning under the longer rule. Keeping the original ten meant we could check only seven to ten of those choices per method. Even a good average error here could reflect the many clear samples. There is too little evidence for a model win.

## Which reading changed?

We followed up after seeing the counts. Comparing the same five cell lines isolates the change in tests from the change in cell types. We flag a median below −20. Both drugs were at 9.22 µM. These scores measure a signal in cells, not the percentage that survived.

| Drug | All 8 lines | Same 5 lines, all tests | Same 5 lines, longer tests |
|---|---:|---:|---:|
| Azacitidine | −16.75 | −15.04 | **−24.39** |
| Thioguanine | **−26.68** | **−28.94** | −9.13 |

**Dropping three cell lines alone didn’t switch the warning.** Changing which tests contributed within each line did. Only one line remained for these drugs when we required longer tests explicitly measuring ATP. Timing, assay, sample and background conditions can all vary. This comparison cannot show that time alone caused the change.

Azacitidine is the one mixed result in the bone search. The new warning is near the 10 µM gene result and above the conservative blood estimate of 2.70 µM, though below the highest estimate of 16.05 µM. Its nearest earlier growth result in this model was reassuring. The combined evidence still argues against promoting the finding.

We also checked five earlier restrictions on how to group cells and select samples. These are exploratory. Requiring exact identity, a sample quality pass and original well records gave **two warnings among 308 longer readings**, azacitidine and disulfiram. Restricting the endpoints by names suggesting no other treatment gave three, including pralatrexate. These are different definitions. The disulfiram result comes from another sample than the similar one-hour reading and the blood estimate needs review. [See the exposure check](CHECKS.md).

[All versions](windows.csv) · [Drug and level detail](positive_windows.csv) · [Within-cell comparison](shared_lines.csv)

## How to audit this

* The [prior rule](TIMING.md) was fixed after seeing the first analysis. This is a sensitivity check. We matched [the source documents](https://opendata.ncats.nih.gov/public/tox21/assay/slp/) by the specific assay version in the annotations. [Each assignment and source digest](timing.csv) is available. No exact file means no matching version by that name. The window uses the period after drug addition before detection steps. We don't know the exact time for each well. A nominal 23.5 hours is in the longer window only.
* Of the 20, ten specify Glo, five Fluor, two use the abbreviation CTF and three do not clearly identify the cell health method. The [CAR publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC6657574/) supports interpreting the two CTF entries as fluorescence. Their classification makes no difference to the ATP-only count. For the one-hour mitochondrial panel we verified ATP in the [publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC4286281/).
* [Per-plan checks in this project](time_plans.csv), [all windows](time_summary.csv) and [errors and fixed choices](time_scores.csv) use the same rule as [the earlier analysis](../outside_growth/REPLAY.md). The plan file can have just a header when no two-lab plan was retained. The error file skips an empty comparison. The [replay](time_checks.py) first recovers the published scores. The original plans and source metadata retain their historical descriptions.

[Back to the paired readings](README.md)
