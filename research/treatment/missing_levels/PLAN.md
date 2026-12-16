# How many missing measurements could change a result?

16 December 2026. Follow-up to the [earlier plan](../available_peaks/PLAN.md). We know the published outcomes, the complete pair counts, the few favorable single readings and some obvious exposure discrepancies. All results will be retrospective.

## Cohort and scope

Take the [revised lookup](../available_peaks/current.csv). Of the original 711 gaps, five need their drug form checked first. A sixth form question, the COPD ranitidine correction, adds one more gap. Leave those six unresolved. For the other 706, use the earlier labels and active [blood references](../media_limits/sources.csv) as conditional limits, never as verified tissue exposures. No predictions will fill missing measurements. Retain 10 µM as the upper limit of the archive. For each drug also report which conclusions would change without that administrative cap.

Check all earlier published profile windows against [the earlier search](../media_limits/limits.csv). Include [individual well averages](../individual_wells/README.md) as a separate sensitivity check. Exclude an individual well level if it mixes unresolved drug forms. Keep missing results visible. Preserve dose precision. Do not average the two sources, combine time points or transport a result from one disease or assay to another.

## Comparability

1. For the original rule, check all possible upper limits, including those not supported by blood data. Select the highest available concentration, then the highest at or below half that. Also check any two, at least twofold apart, including skipped readings and backtracking. Count opportunities that only improve after seeing the outcomes. Report these separately and check repeatability, agreement with ParticleGAN and the earlier secondary references.
2. For each positive lower free peak, find the minimum number of added concentrations that could possibly give a favorable pair for **all active estimates** under the original rule. First require the same pair over the whole range. Then allow the pair to vary as the limit changes. Do not silently drop any existing level. Use the direct reference first, then require agreement with the separate ParticleGAN reference and test the repeat, sensitivity and growth conditions separately. This is a best case. The new readings may fail. For a fixed proposed pair a miss at either level is sufficient to stop. Report when adding only a lower reading can finish a comparison but cannot make it pass.
3. Cross-check the arithmetic by enumerating exact changes in the selection rule. Keep technical repetition separate from independent donors. Include the original model lists and the existing measurement plans, with no reranking. Where a published blood estimate is a potential outlier, flag it for source review. Do not replace a concentration or alter a frozen result based on how much it helps.

Report blockers by medicine and disease. A lab result can help decide what to measure next. It cannot establish safety, symptom improvement or repair.
