# Do the archived forecasts change a group-level decision?

This retrospective sensitivity analysis uses the previously published later outcomes and predictions in [the archived results](../results.json) (SHA-256 `2b59e7fd81f7ce9a3ba3e13f7ce75f0f780b14bbd3421b19b9661a3e9c49c28f`). The outcomes were public before this analysis. This protocol fixes the thresholds and aggregation before calculating decision loss. Take the common later comparator risk from the `control` arm. Keep all seven forecasts and all intervention arms. Do not refit the models or select a variant based on this comparison.

For each intervention arm, absolute benefit is the comparator risk minus the intervention risk. At a hypothetical minimum worthwhile absolute benefit *t*, act if the forecast benefit exceeds *t*. Use the observed group difference as a descriptive reference choice. If the two choices disagree, the loss is the absolute distance between the observed benefit and *t*. Agreement has zero loss. This amounts to assigning a utility of zero to declining and a utility of observed benefit minus *t* to acting. Harm and burden are represented solely by the hypothetical threshold. These values do not measure patient preferences or individual net benefit.

Report decisions at 0, 1, 2.5, 5 and 10 percentage points. For the summary, average the loss over a uniform range of thresholds from 0 to 10 percentage points, then equally over intervention arms. Compute the integral exactly over the intervals separated by the observed and forecast benefit. Report units of event equivalents per 1,000 people. Use an independent numerical integration to verify the result. This score describes sensitivity to the assumed burden. It has no sampling confidence interval and forecasts share the observed later comparator.

Linked claims are crude fractions with unequal observation and censoring. Arms share a control. A choice here cannot establish prevention of dementia.

Review independent randomized clinical outcomes separately. Comparisons across a different drug, control, outcome or follow-up cannot serve as a validation label for the archived forecasts. Trials awaiting posted results retain pending status.
