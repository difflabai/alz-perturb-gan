# Why we recomputed every prompt

20 December 2026. The cached CellGemma calculation failed the pre-existing numerical check for the first osteoporosis vehicle prompt at 4,139 tokens. It assigned 0.59165280 probability to the signed genes on the panel. A complete forward pass gave 0.60170570. Their cosine was 0.999114. The absolute gap in mass was 0.010053, just above the 0.01 tolerance. We had no result on the expanded treatment outcomes. We stopped the cached COPD run during its second profile and excluded its vehicle predictions. We did not use the cache for Alzheimer’s.

Use **full sequences on every branch for every disease**, keeping the model, precision, gene panel, blank, eligibility, drug order rule and numerical thresholds. Read the sign probability one token before the gene probability from the causal model. Require identical pre-sign logits on the four branches and compare with separate full passes for the first drug and the blank in each profile. This choice uses more computation. Do not combine predictions from the original and replacement calculations.

The [test plan](BLOOD_PLAN.md), [additional checks](BLOOD_RULES.md) and [training comparisons](BLOOD_SUBSETS.md) stand. Keep the two original attempts in this record to distinguish a numerical issue from a poor forecast.
