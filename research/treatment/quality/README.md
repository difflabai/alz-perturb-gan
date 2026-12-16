# Which Alzheimer’s disease results have repeat measurements?

**Earlier lab counts.** [See the updated blood measurements and lab decisions](../exposure_gaps/README.md).

**All ten medicines still fell short with repeated measurements.** Even looking at rejected profiles, we couldn’t find two levels in range for any of the 183 unresolved medicines.

We looked for any usable individual measurements in the original experiment. None was close enough to fill any of the 68 proposed readings. The [separate neural experiment](../neural/README.md) uses different cells and cannot supply a repeat for this one.

[Check each medicine](https://difflabai.github.io/alz-perturb-gan/#repeats) · [All repeat counts](quality.csv) · [Original results](../clinical_levels/README.md)

## What do we mean by a repeat?

The original screen used combined gene readings that passed the source’s checks. We went back to 4,152 sample records behind 1,413 profiles in NPC neural precursor cells, including rejected profiles. We asked for a passing sample on **two different lab plates at each drug level**. That tests how much evidence supports a comparison. A quality flag cannot tell us whether individual wells changed in the same direction.

| What happened to the 10 medicines that fell short? | Medicines |
|---|---:|
| Two plates at each original level | 10 |
| Two plates at other measured levels, still fell short | 0 |
| Could no longer check both levels | 0 |

We kept the original cell type, 24-hour time, blood estimates and thresholds. For the second row, we removed concentrations without repeat measurements and applied the same selection rule across every exposure estimate. The measured reference and the ParticleGAN reference gave the same conclusions. See [the selected levels](windows.csv).

Stricter versions give different counts. Requiring two passing plates in **each contributing profile** kept 8 of the 10 original comparisons. Requiring two passing plates at each level **and no failing sample** kept 5. These are sensitivity checks. We have the combined gene measurements and the flags for individual samples. We cannot subtract a failed sample from a combined score.

## Can we recover an incomplete test?

No unresolved comparison had measurements at two sufficiently separated levels within the lower blood estimate, even before applying the individual quality checks.

Even allowing a factor of 1.25 between readings within each level recovered no pairs. Even allowing levels up to 1.5 times apart in each band gave no complete pair.

The missing information is a second reachable level in neural precursor cells, two lower readings or a credible blood estimate. A blood level alone cannot tell us whether a drug reaches the brain. Across all 34 [follow-up plans](../common_levels/measurements.csv) there were 68 missing gene readings. A passing sample existed at **none** of those exact levels. None was within a factor of 1.25 either.

Of 7 [higher readings that missed the gene target](../first_result/partial.csv), **7** had at least two passing plates. Ten comparisons are too few to settle the choice of ranking model.

## Did the models save work?

Among the 7 repeated pairs with predictions for both levels, testing the lower level first would have avoided 7 second tests. ParticleGAN 0.18.1 would have avoided 6, a linear model 7 and the CellGemma drug model 6. All these medicines fell short in the original test. We cannot estimate how many promising medicines a method would identify from this comparison.

[All methods](order.csv) · [Plan recorded before comparing methods](https://github.com/difflabai/alz-perturb-gan/commit/63403614f45387e6f2ec5ce2e9966a3a206104cc) · [Reproduce the audit](REPLAY.md)

These are technical repeats in one cell line. They add no participants. The comparison cannot establish memory or daily independence.
