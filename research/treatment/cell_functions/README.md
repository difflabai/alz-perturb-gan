# Did the new tests reveal a safer lead for memory?

**The full experiment added nine medicines. No result here measured memory.** Six medicines raised a growth warning somewhere in the test. For three, we found no such pair of warnings at levels that fit our blood estimates. For the other three we couldn’t tell.

![15 samples found by ID in the smaller archive and 9 more in the original data. Of 24 medicines, 6 raised a growth warning and 4 were unclear.](../../../docs/growth-records.svg)

[Look up the recovered medicines](https://difflabai.github.io/alz-perturb-gan/#rawextra) · [Growth warnings](https://difflabai.github.io/alz-perturb-gan/#rawflag) · [All measurements](series.csv.gz) · [Reproduce the check](REPLAY.md)

## What changed?

The [original experiment](https://pubchem.ncbi.nlm.nih.gov/bioassay/651696) recorded 461 samples. Only 272 were represented in the [smaller archive](https://www.ebi.ac.uk/chembl/explore/assay/CHEMBL2114777). We matched the exact chemical structures and read every original series. **9 of our 24 medicines were missing by sample ID.** Of those, 5 gave enough information to compare and 4 raised a warning.

Every submitted label said “inactive”. The underlying readings told us more. Each growth warning here means that human mesenchymal cells produced less than 80% of the solvent control signal at **two consecutive concentrations**. The test measured cell energy after 48 hours. It can flag slower growth, fewer cells or changes in metabolism. A drug’s effect on this signal may have little to do with the disease.

| Which medicines could we check? | Number |
| --- | ---: |
| Exact matches with a result on this rule | 20 |
| Of those, still missing gene or blood data | 15 |
| Of those, no clear answer in either earlier cell search | 8 |
| Readings near both 1 and 10 µM, regardless of gene data | 2 |

The last row is small because the concentrations in the original experiment rarely lined up with the gene tests. A missing growth reading is still missing. We could compare the two experiments 52 times for 17 medicines at levels within a factor of 1.25. They gave different answers 8 times. [Compare both readings](growth.csv).

## Would it change the next experiment?

One [human cell experiment](https://doi.org/10.1016/j.bmc.2019.03.022) reported 50%, 45% and 16% on the same neurite growth measure for mifepristone, tretinoin and dexamethasone. The level was 1 µM for each, more than 12 times even the highest of the three free blood estimates. A [different experiment](https://doi.org/10.1021/acsmedchemlett.8b00507) marked vorinostat toxic on its neurite measure at 10 µM. Changes in nerve-like extensions of a cancer cell line cannot establish recovery of memory or everyday function. Selected amyloid and tau records are in the data table. They are not pooled across assays.

**Quizartinib needs a recheck.** One value was 77% at 0.00232 µM. The neighboring readings were 96% and 111%. Our earlier growth panel was at 136% near the dip. The blood estimate also needs care. The parent drug is [at least 99% bound in plasma](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=29cdbcfe-497d-4e78-bb7b-2d4acafe8e86). An estimate assuming exactly 99% binding can overstate the amount available. We would not let that isolated dip decide the gene comparison.

## Did any ranking avoid these problems?

ParticleGAN’s two lists each had three warnings and one unknown in ten. The measured versions picked the same medicines. CellGemma’s drug list had two warnings and four unknowns. That leaves the order uncertain.

| Ten choices per method | Warning | No such warning | Unknown |
| --- | ---: | ---: | ---: |
| CellGemma drug | 2 | 4 | 4 |
| ParticleGAN | 3 | 6 | 1 |
| ParticleGAN repeat | 3 | 6 | 1 |
| Measured substitute | 3 | 6 | 1 |
| Measured substitute repeat | 3 | 6 | 1 |

All 33 methods had the same 22 medicines to choose from. 4 had a warning among 18 with usable results. Even if every unknown went either way, **177 of 528 pairs of lists** differed in the number of growth warnings. That is a comparison on this lab signal only. It cannot tell us which model would find a working treatment. [Compare the full rankings](methods.csv) · [Every pair of lists](paired.csv.gz).

[Other functional measurements](comparisons.csv) · [Earlier cell tests](../original_screens/README.md) · [Study plan](PLAN.md) · [How we interpreted the measurements](CROSSCHECK.md)
