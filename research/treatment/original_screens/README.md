# Did either amyloid signal hold up in nerve cells?

**Two drugs lowered an amyloid marker. Cell counts fell even more.** In a separate test at the same drug level, albendazole and trifluridine left about half the usual number of nerve cells. Both failed our cell-health check.

![With albendazole, amyloid was 71% of control and cell count was 47%. With trifluridine, amyloid was 72% and cell count was 52%. We required at least 90% of the control cell count.](../../../docs/screen-check.svg)

[Find a medicine](https://difflabai.github.io/alz-perturb-gan/#screenknown) · [Chart data](chart.csv) · [All results](results.csv) · [All 33 rankings](methods.csv) · [Reproduce the search](REPLAY.md)

## What did the extra data solve?

**96 of the 183 incomplete medicines** had a clear result on at least one other measure in this search. We found 100 with the exact chemical identity. 4 had only inconclusive or incomplete results. Including [verified salt forms](MATERIALS.md) separately raised coverage to **119**. We counted each drug once even if several experiments included it.

4 gained a result that our [earlier cell search](../cell_checks/README.md) didn’t provide. Across those two searches, coverage grew from 143 to 147 using exact matches here. A negative result counts as evidence. These are different measurements. None fills in a missing gene test or changes the [original treatment decision](../parent_levels/current.csv).

## Why did we set both medicines aside?

A protein called APP is a starting material for amyloid. We looked for drugs that lower a light signal linked to APP production. Both [albendazole and trifluridine](https://pubchem.ncbi.nlm.nih.gov/bioassay/1285) met our rule. The lab scored the [enzyme control](https://pubchem.ncbi.nlm.nih.gov/bioassay/1006) inactive for both. Its opposite-direction test used the same readings with the sign reversed. We did not count that as a repeat.

We matched them to a [separate study in human nerve cells](https://pubmed.ncbi.nlm.nih.gov/29166618/) at the **same 2 µM level**. The [earlier rule](../cell_checks/PLAN.md) required at least 90% of the control cell count alongside a lower amyloid marker and no rise in its ratio to another marker.

| Medicine | Fall in APP signal | Amyloid marker left | Cells left |
|---|---:|---:|---:|
| Albendazole | 92% (one reading) | 71% | 47% |
| Trifluridine | 59% (two readings) | 72% | 52% |

For both medicines, the cell count fell more than the amyloid marker did. Fewer cells could explain at least some of the apparent improvement. Neither experiment measured memory. We need evidence of healthier nerve cell function at a feasible level before considering either drug further.

* For **albendazole**, our [earlier study of the original drug](../active_parent/README.md) put the highest estimated free peak at 0.053 µM. The test used about 37 times that amount. Our other project found the [same substance affected a light-producing enzyme](https://pubchem.ncbi.nlm.nih.gov/bioassay/588342) in another setup. The fitted halfway point was 3.01 µM. This is an additional reason for caution. It does not prove interference accounted for the original result.
* For **trifluridine**, the [human study, table 14](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2015/207981Orig1s000ClinPharmR.pdf#page=26) used the drug in combination with tipiracil. The highest reported cycle mean was 5,458 ng/mL. [More than 96% binds to plasma proteins](https://www.dailymed.nlm.nih.gov/dailymed/fda/fdaDrugXsl.cfm?setid=f5beed22-d71d-4c0d-8dca-2c7317d65d85&type=display). That puts the estimated free amount below 0.74 µM for that mean. Neither the combination nor a blood measurement establishes the amount in the brain with trifluridine alone.

## What about tau?

We looked for less clumping of a fragment of tau by two measurements with an optical control that stayed quiet. We required all three results on the same substance. **None of the 92 ranked medicines clearly passed.** Five are unresolved. This test used mutant tau outside cells. It cannot show how the brain responds.

Among 453 exact matches in our wider library, none passed all three checks. Including salt forms added one research compound, [CID 124333](https://pubchem.ncbi.nlm.nih.gov/compound/124333). The measured substance, [SID 11114297](https://pubchem.ncbi.nlm.nih.gov/substance/11114297), had fitted halfway points of 7.94 and 3.98 µM. We have no matched evidence of improved nerve cell function, human exposure or tolerable harms here. It is a possible assay control.

## Did ParticleGAN pick better drugs?

**No.** Only one of ten medicines from each original ParticleGAN list had an exact match in the APP test. We let all 33 methods choose ten from the same 32 tested drugs. CellGemma’s drug ranking put albendazole tenth. Eleven methods found trifluridine, including the shorter 300-step ParticleGAN run. None found both. Each full ParticleGAN run missed both. They placed the two hits at 25 and 26, then 23 and 32. Random selection would average 0.63 hits in ten.

Replacing generated inputs with measured ones left the ordering of all 60 hit–miss pairs unchanged in both runs. Chemical similarity correctly ordered 32 of those pairs. The two ParticleGAN runs got 12 and eight. All 60 pairs depend on the same two hits. Neither is a convincing treatment lead.

## What did the models have to work with?

| Test | Ranked drugs | Met the rule | Fell short | Unknown |
|---|---:|---:|---:|---:|
| Tau clumping | 92 | 0 | 87 | 5 |
| APP production signal | 32 | 2 | 30 | 0 |

Each row uses its own exact matches. We kept the [original lists](../repurpose/README.md) and also asked every method to choose ten from the same set in each row. Predictions came from an earlier gene study, including ParticleGAN 0.18.1 with the Alzheimer’s v17 setup. We saved the [lists and identifiers](https://github.com/difflabai/alz-perturb-gan/commit/36a73aff9e8a4b7ea0230932b86488b34662b2ec) before processing activities. The models never trained on these outcomes here. Earlier databases may include related tests.

[Individual medicines](medicines.csv) · [Unresolved comparisons](all_pairs.csv) · [Changes in rank](rank_pairs.csv) · [Signals and follow-ups](signals.csv) · [Recorded levels](curves.csv) · [Human levels](blood.csv)

A worthwhile repeat would need to show lower amyloid with healthy cells at a level the brain could reach. These tests tell us nothing directly about memory.
