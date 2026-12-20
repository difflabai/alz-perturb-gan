# Diagnose the drop outside the training study

20 December 2026. These are follow-ups to the [first outside results](blood/outside.csv). We have seen the results, source designs, controls present and sample ordering. We are still running the drug forecasts. We have not examined the expanded treatment scores. Do not use this exercise to revise the chosen direction, select drugs, change the [plan](BLOOD_PLAN.md) or claim confirmation. No new people enter the primary comparison.

The treatment decision is whether using a blood model should change which experiments we prioritize. Separate agreement with the training **label**, a different clinical outcome and any measured effect of a drug.

## Is the problem diagnosis, progression, or both?

For the lamivudine and saracatinib question, isolate the change in endpoint. Test GSE63060 and GSE63061 in opposite directions on Alzheimer’s versus controls, keeping mild impairment out. For each study use both the full and paired age/sex training scores. Report AUC, age alone and the rank association after adjusting for age and sex. Both batches come from one study with uncertain participant overlap. Check whether mild impairment generally falls between the two extremes in the other batch, without relabeling it as progression.

On GSE282742 use the 51 people with known age to estimate whether the score adds information after age and sex. Re-evaluate all ordered case-control pairs with **both people withheld together**. Train a logistic regression on the other people after standardization inside that fit, C=1 and an unpenalized intercept. Compare age alone, age and sex, each RNA score alone and age and sex plus one score. Use held-pair discrimination. Separately evaluate probability error with ordinary leave-one-person-out Brier scores and log loss. Report the prior probability from training people, age and sex, each score and each addition. A useful change would require a positive difference in discrimination and reductions in both errors over age and sex in both batches. Also report the result for the matched age/sex training subsets. This cannot establish independent generalization. No new medication priority can follow from these data.

Compare Alzheimer’s versus stable mild impairment in GSE282742 on the earliest available AD visit per person, excluding all people who ever appear as mild impairment. This is a secondary disease-stage comparison with potential age imbalance. Keep the earlier progression analysis on the same 52 participants with its own assessment and do not combine counts.

Use 5,000 whole-person or whole-sample bootstrap draws (seed 20261221), preserving group totals for discrimination. Always reuse identical draws for paired differences. Keep unrounded outputs and limitations visible. Where participants cannot be linked across studies the sampling unit is the array, and limits may be too narrow.
