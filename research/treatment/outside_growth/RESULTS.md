# Can an extra lab help us decide what to measure?

**Timing correction, 17 December.** The second lab used several cell health tests with different reading times. [Checking the source records](../cell_readouts/TIMES.md) shows which conclusions still hold. The original archive labels overstated how closely these tests matched.

**Yes for planning experiments. The drug results stay unchanged.** We found two comparable checks for 25 of 64 proposed experiments. Nineteen have the strongest documentation. All still lack both gene readings.

| What we can compare | COPD | Osteoporosis | Alzheimer’s | Across studies |
|---|---:|---:|---:|---:|
| Earlier proposals | 27 | 12 | 25 | 64 |
| Both levels near readings in another lab | 9 | 1 | 11 | 21 |
| Same test, sample and cell lines at both levels | 8 | 1 | 10 | 19 |
| Also keeps both choices across blood studies | 7 | 1 | 9 | 17 |
| Allow a different pair from the earlier menu | 11 | 3 | 11 | 25 |
| Require exact drug, analytical pass and well links too | 8 | 2 | 9 | 19 |

The last two rows are separate searches with different documentation requirements. Eighteen of the 25 first choices have full documentation. A different pair for cimetidine brings the strict count to 19. Keeping the earlier levels gives 15 under the same strict requirement. Allowing levels to differ by a factor of 1.1 instead of 1.25 leaves nine strict comparisons. Allowing twofold leaves 20. Every comparison requires the two concentrations **within** a given lab to be at least twofold apart.

We counted the common cell lines after grouping HEK293 variants together. Each of the 19 has at least four lines and seven tests with matching sample and endpoint identifiers. We chose alternate levels based on coverage, not response. No shared line crossed the warning threshold at either selected concentration. Different cells, durations and media make this at most a check for an obvious problem. We found **no matching pair in the relevant airway, immune or neural panel** for the original 64 at the 1.25 tolerance.

## What would we learn first?

There are 15 medicines among the 19 plans. Four pairs can use the same levels in two studies. Mebendazole appears in COPD and osteoporosis. Domperidone, nilutamide and riluzole appear in COPD and Alzheimer’s. One setup could support two separate gene tests, but a readout in one cell type cannot stand in for another. There are 38 drug, concentration and cell combinations before repeats or controls.

Only four of the 19 plans belong to any of the original 33 top tens. Riluzole in the COPD search made one ParticleGAN top ten. Domperidone and nilutamide in the Alzheimer’s search made both CellGemma lists based on cell profiles. Cimetidine made the chemical input list for CellGemma. These choices let us test how some predictions fare. They cannot decide a model comparison by themselves. All the plans still need evidence on cell function and harms before a claim about people.

[Compare the 25 plans](three_studies.csv) · [Original proposals](../missing_levels/cross_project.csv) · [Measurement criteria](MATCHING.md)

### What about the other plans?

* Six original choices no longer work in every group we checked. In four, an estimate is below the top proposed level. For palbociclib and ruxolitinib, a **higher** estimate brings an existing measurement into play. Nilotinib has a lower pair with earlier growth evidence. This leaves 59 of the 64 with at least one pair that works across the blood studies, before asking the second lab to match.
* Sanger supplies options for nine drug and study combinations, including two beyond those 64. Neither new pair qualifies for the matched list. Docetaxel has warnings at higher levels. Tretinoin has lower counts of immature neurons near both levels. Different controls on a single screen are not independent experiments. The Sanger-only entries retain their own status.
* Methotrexate has a well documented growth and cell health comparison for COPD. In a separate [immature neuron assay](https://clowder.edap-cluster.com/files/66df2dc2e4b0a7c65d2edf68/blob#page=1) the cell count at 0.001 µM was 78% of its reference. The count was 105% at 0.003 µM. That calls for review before advancing this plan. It does not establish a clinical effect.
* Of the 710 incomplete drug and disease comparisons, 403 had a usable cell health measurement and 257 had two levels within the original lower blood estimate. They still need the other measurements. Among 341 previously assessed comparisons, 144 had two nearby levels with a cell health reading. Requiring adequate separation and the earlier lower blood estimate leaves 139 using the nearest levels. Requiring the same sample, endpoints and cell lines at both levels gives 100, including 56 where the original growth comparison was unavailable. All 56 already missed on gene activity.
* One earlier growth reading did double duty in 22 original pairs. Eight have separate, adequately spaced nearest readings of cell health within range. Searching all nearby combinations raises that to nine. Only vorinostat in COPD has the same tests in at least three grouped cell lines at both levels. Its gene result still falls short.

## Did ParticleGAN help predict a warning?

**One event is too few to pick a model.** We asked an existing model to predict where a second lab could flag poor cell health despite a reassuring first screen. The new lab reports changes in cell signals relative to two controls. A value below −20 on its scale is our flag. It does **not** mean less than 80% survival. We locked model predictions and choices before inspecting the corresponding outcomes.

Of 15,990 concentrations for 344 medicines with at least three lines, 383 flagged a low median in 89 medicines. There was a two-thirds majority at 256 of the 383. At 777 additional concentrations at least one cell line crossed the threshold without a low overall median. Only 540 levels have multiple sample codes within any one test after grouping suffixes. In 6,526 observations for 266 medicines within the lower blood estimate, 26 flags were concentrated in disulfiram and methotrexate. A flag anywhere in the range can occur far above a proposed pair. Repeat observations do not add medicines or donors.

Matching the original growth study and excluding training relatives left 659 measurements for 99 medicines from 88 chemical families. The one flag was for thioguanine at 9.22 µM, above our earlier lower estimate. Six of eight lines crossed the threshold there. Only one medicine had a flag, regardless of how many methods picked it. The two tables below describe this same test.

| Prediction method | Flags in ten | Mean squared error ↓ | Average precision ↑ |
|---|---:|---:|---:|
| Concentration and lab | 0 | 0.0124 | 0.017 |
| Distribution of earlier growth readings | 1 | 0.0186 | 1.000 |
| Earlier growth curve | 0 | 0.0276 | 0.042 |
| CellGemma with measured profiles | 1 | 0.0366 | 0.070 |
| CellGemma with generated profiles | 0 | 0.0373 | 0.053 |
| Ordinary combined model | 0 | 0.0302 | 0.019 |
| ParticleGAN, completed original run | 0 | 0.0266 | 0.054 |

All ten choices were measurable for each method above. The curve and ParticleGAN shared nine choices. The error difference for ParticleGAN minus the curve was −0.00094, with a family resampling interval from −0.01163 to +0.00836. An always-zero probability would score 0.00126 on this test while failing to distinguish any medicines. This illustrates why lower error alone cannot justify a model here. The completed ParticleGAN proposal gave about 71% of its weight to a constant. The other original run failed in development and remains a failure. No refitting on this archive was used to remedy it.

| Fraction of development families | 25% | 50% | 75% | 100% |
|---|---:|---:|---:|---:|
| Distribution | 0.0238 | 0.0185 | 0.0207 | 0.0186 |
| Growth curve | 0.0410 | 0.0293 | 0.0290 | 0.0276 |
| Ordinary combined model | 0.0390 | 0.0231 | 0.0319 | 0.0302 |
| ParticleGAN | 0.0280 | 0.0244 | 0.0307 | 0.0266 |

Errors give every medicine the same total weight. Five measurements crossed −10, one crossed −20 and none crossed −30. **None** of the 324 matched measurements for 76 medicines in the earlier estimated blood range crossed even −10. Precision is undefined there. Limiting the data to exact structures with analytical passes and linked wells retained 308 levels and no flags. Only five of ParticleGAN’s ten full-range picks remained measurable under that restriction. Excluding antagonist and named co-treatment backgrounds instead yielded three flags, one in ParticleGAN’s ten. The difference depends on the assay.

Azacitidine illustrates why context matters. Near the alternate 10 µM level the median was −16.75 with three of eight lines below −20. Restricting to analytically reviewed samples gave −20.69 in five lines. Removing the named co-treatment backgrounds gave −26.55 in six. None overrides the earlier growth warnings.

[All model results](methods.csv) · [Predictions and choices](choices.csv.gz) · [Results by threshold and training size](scores.csv.gz) · [Paired differences](paired.csv) · [Original growth models](../growth_transfer/README.md) · [Assay checks](REPLAY.md)
