# Could we compare more medicines if some of the drug binds in the dish?

16 December 2026. Retrospective sensitivity analysis of the [current search](../exposure_gaps/README.md). We know the fixed-concentration results, possible gene and growth windows and some unrelated binding measurements. This is a way to prioritize missing measurements. Nothing here can promote a medicine or replace a missing result.

## Compare what can reach cells

We currently compare the amount added to the dish with the estimated peak of **free** drug in blood. Some of what we add can stick to proteins or other material. Go back to each reference used for a reported free peak. Match the same chemical parent and total peak in the same study, keep upper limits distinct and keep different studies separate.

For total blood concentration T and fractions available in blood b and medium m, the equivalent amount added to the dish is T × b / m. If the drug is at least as available in the dish as in blood (0 < b ≤ m ≤ 1), the equivalent amount lies between T × b and T. Use the full interval including limiting endpoints. Total blood is a **conditional** limit. Protein composition, uptake, binding to plastic, metabolism, tissue accumulation or a different observation time can violate the comparison. Without a blood measurement, ask only what any nonnegative limit could select. Never infer equivalence from a missing measurement.

## Replay the same tests

* Use all medicines in each project. Use only active blood sources from the current analysis. Check secondary and inactive sources separately. Do not combine the highest total from one reference with the lowest binding from another.
* As before, choose the highest eligible level and the highest one at most half that level. Check every change of pair over the interval. Do not skip intervening levels to find a hit. Use the original gene threshold and growth rule for each project. Repeat with the frozen ParticleGAN 0.18.1 reference. Check the number of plates supporting the original measurements. Test the ordinary blood-only rule as a control.
* For unresolved comparisons distinguish missing levels at any limit, pairs beyond even the total, pairs already possible for some blood estimates, and pairs that need binding to help. For each, state what its best possible outcome would still lack. Record which combinations could clear the screen, where they fail and whether the same change in conditions would work across sources. Also check whether a different choice would reverse a previous shortfall.
* Stress a simple model with one nonsaturating class of binding sites diluted by a factor d relative to blood. Then m = b / (b + d × (1 − b)). The equivalent nominal limit is the weighted average of free and total levels, with weight d on total. At b = 0 use only a limiting envelope. Sweep effective fractions 0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5 and 1. Neither a serum percentage nor these values establish an actual d.

## Check the assumption against measurements

Use observed free-to-nominal ratios in the [external media comparison](../common_levels/REPLAY.md). Match human fractions by full parent structure in [Krumpholz and colleagues](https://doi.org/10.1093/database/baae063), retain rows with a measured positive mean, and take the median within each drug. Also check the existing blood references separately. Use each medium's reported serum fraction as a deliberately simple proxy for d. Compare absolute log2 error against assuming everything is free, transferring the human blood fraction unchanged and using the median observed fraction for **other** drugs in the same medium. Average errors within a drug first, then across drugs. Hold out all matrices for the test drug from the empirical baseline. Count individual violations of the assumed ordering. The media and experiments differ from ours. These observations cannot fill in a particular drug's effective exposure.

Study differences, exposure duration, growth in other cells, donor comparisons, harms and functional outcomes remain independent limits. Multi-level evidence in a model is insufficient for patient use.
