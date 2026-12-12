# A registry field can reverse the interpretation of rilapladib

**Share this as a data check.** The selected [working memory and executive function comparison](TRIALS.md) still favors rilapladib at 24 weeks on a nominal test. The arm text for a different measurement conflicts internally. Five other values stored under `pValue` match probabilities of benefit in the publication. Using the wrong field can reverse a conclusion drawn by an automated reader.

## Two checks anyone can reproduce

1. Open [NCT01428453 results](https://clinicaltrials.gov/study/NCT01428453?tab=results), outcome 8, percentage inhibition of plasma Lp-PLA₂ activity. In the [public API](https://clinicaltrials.gov/api/v2/studies/NCT01428453), compare each group's title with its description. OG000 is titled placebo but the description names 250 mg rilapladib. OG001 has the reverse conflict. Nine other outcome tables use the opposite assignment of the two descriptions. The values by title are −3.86% for placebo and 83.59% for rilapladib. The [study publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC5975052/) independently reports about 80% suppression of enzyme activity on rilapladib. Use that cross-check for direction. Keep the discrepancy visible pending confirmation by the data owner.
2. Compare outcome 5, the CSF albumin quotient, with Table 2 and the results section of the same paper. The adjusted drug–placebo difference is −0.24 with a 95% interval of −0.74 to +0.26. The registry’s `pValue` is 0.828. The authors describe about an **83% posterior probability favoring treatment**. For outcome 9 the effect on the overall cognitive composite was +0.138 (0.010 to 0.267). The corresponding 0.982 is also a posterior probability. The [field-by-field comparison](interpretation.csv) distinguishes these entries from the two nominal P values. It preserves the posted intervals. The CSF Aβ40 limits differ slightly from the paper.

There is no contradiction between a large probability of benefit and a positive confidence interval. The mistake would be treating that large probability as a conventional two-sided P value. A posterior probability is conditional on the statistical model and data. It does not give an individual’s chance of recovery.

## What changed in our analysis?

**No verdicts or ranks changed.** Outcome 4, the selected cognitive result, has consistent group labels. The nominal P value is 0.026. The CSF Aβ42 result had P = 0.133. Both are separate from the probability fields. The serious-event denominators come from a separate module. The enzyme measurement is pharmacodynamic evidence only. The albumin quotient interval includes zero and does not establish improved barrier function. Daily function was not the selected endpoint.

[Audit all three projects](https://github.com/difflabai/copd-perturb-gan/tree/research/treatment-focus/research/treatment/trial_effects) · [This project’s checks](field_audit.csv) · [Frozen study record hash](results_hashes.csv)

## Text for the record owner

> Could you check the outcome 8 arm descriptions in [NCT01428453](https://clinicaltrials.gov/study/NCT01428453?tab=results)? They appear transposed relative to the titles and the other nine outcome tables. Could you also clarify the probability fields for the albumin quotient and overall cognition, which correspond to Bayesian probabilities in [the paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5975052/)? A short field comment would help downstream readers distinguish the two types of statistic.

Draft only. No external correspondence has been sent.
