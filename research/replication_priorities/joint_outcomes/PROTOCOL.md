# Can a patient meet the clinical goal without the specified adverse event?

The analyses use already published aggregate results. Sources, endpoints and rules below were selected before scoring these joint outcomes. Repetition of an outcome across analyses creates no additional participants.

| Disease | Historical safety data for model | Evaluation trial | Favorable joint status |
| --- | --- | --- | --- |
| Alzheimer’s agitation | Multinational brexpiprazole trial 213 | Flexible-dose trial 284 | At least 30% improvement on the Cohen-Mansfield Agitation Inventory at week 12 under the study’s response definition and no adverse-event study exit |
| Osteoporosis | FRAME | ARCH | No recorded first-year clinical fracture and no adjudicated major cardiovascular event |
| COPD | ETHOS higher-dose triple vs dual bronchodilator | IMPACT triple vs dual bronchodilator | No recorded moderate/severe exacerbation and no radiographically confirmed pneumonia through week 52 |

## Trial evidence

Use published participant counts, respecting endpoint definitions, analysis sets and treatment assignment. Also describe trial 213 and FRAME as historical comparisons. Use the reported IMPACT union of events to score the actual joint status and repeat the descriptive comparison for investigator-reported pneumonia. Count people once even if they had both events. Summarize the percentage with a favorable outcome in each arm and the active-minus-comparator difference. The comparison concerns randomized group risks. It cannot identify a person whose outcome was changed by treatment.

If the overlap of favorable efficacy status and harm is unknown, allow any overlap consistent with both marginal counts. Allow either status for people excluded from an analysis set. For safety results grouped by treatment received in the bone trials, enumerate how many recorded events belonged to participants assigned to the comparator who received romosozumab. Reassign the same events to their randomized group before allowing unmeasured outcomes. Report ranges consistent with the available counts separately from sampling uncertainty. For the latter, take the envelope of arm-level exact binomial intervals (97.5% two-sided per arm, Bonferroni simultaneous at least 95%) over feasible counts and subtract opposing endpoints. This is a conservative per-comparison interval under independent sampling within arms. Analysis-set bounds address missing membership and overlap. Censored or imputed observations within reported endpoints keep the trial-specific definition.

## Model and comparator

Use earlier trial harm counts alone to train the two arms separately with released ParticleGAN 0.16.2 and the shared ALZ Unified v17 formulation. Use the two existing primary enriched seeds, 22 and 251, 3,000 updates, positive-draw risks corrected for enrichment and averaged across seeds. The comparator uses the original unadjusted arm frequencies. For each target arm, give both forecasts its observed efficacy proportion from the published efficacy analysis and assume independence to obtain a predicted joint proportion. This is a conditional forecast with one observed target margin. It is not a prediction from baseline features. Keep the actual joint status hidden from the forecast calculation.

Score the difference between arms in percentage points and the equally weighted individual Brier score where joint outcomes are measured. With unreported overlap, report the minimum and maximum possible absolute error of the contrast against the feasible range (use its continuous envelope for the minimum), and identify a winner only if it is closer throughout the range. Record empirical overlap in IMPACT and compare actual joint frequencies with the independence calculation using both observed target margins. This check distinguishes error due to substituting historical safety rates from error due to assuming independent events. A fresh comparison in a new randomized population with both outcomes measured in each person is required for claims about predictive generalization.
