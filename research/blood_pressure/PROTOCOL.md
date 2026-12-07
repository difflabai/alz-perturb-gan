# Can a US trial forecast the dementia benefit of a rural hypertension program?

The treatment decision is whether a community can use a US blood-pressure trial to plan the expected dementia benefit of an intensive program, and whether age or baseline systolic pressure can justify prioritizing scarce places. This is a retrospective transport test. The published overall Chinese risks and several subgroup results were known when this plan was written. The protocol precedes model fitting and scoring. No Chinese outcomes enter training.

## Development and prediction

Use the original SPRINT MIND probable-dementia counts and person-years in Table 2. Fit two categorical conditions, one for cases and one for person-time. The binary observation in either condition is intensive versus standard assignment. The ratio of the intensive-to-standard odds among cases to those among person-years estimates the intensive-to-standard incidence rate ratio. Person-years are exposure weights. They do not increase the participant count.

Use the checked-in ALZ Unified v17 primary and challenger, both seeds and 3,000 updates. Use the fraction of positive draws among 4,096 per condition. Pool the two seeds' probabilities within configuration before calculating the ratio. Retain both settings and results at 750, 1,500 and 3,000 steps. Undefined odds count as a failed model. No seed or checkpoint selection.

Multiply the local usual-care probability by the source contrast, bounding predictions to [0,1]. This maps an incidence rate ratio to an approximate cumulative risk ratio. A sensitivity calculation uses 1 − (1 − control risk) raised to the source rate ratio, assuming proportional constant hazards and ignoring competing events. Compare the primary model with usual care alone, the empirical SPRINT rate ratio, that ratio shrunk halfway to 1 on the log scale, and the published SPRINT hazard ratio. All rules use the same local control rates.

## External evaluation

Use the CRHCP four-year assessed dementia risk overall and separately in the two published age groups and two systolic pressure groups. The primary must improve absolute error by at least one diagnosis per 1,000 assessed people over every clinical comparator both overall and on the unweighted mean of the four subgroup errors. The two partitions contain the same people. Report each group, keep cluster-aware published effect intervals and interaction tests and avoid an independent-patient confidence interval for model superiority. The seven-year conference percentages from the same villages are a descriptive follow-up.

For each partition, standardize absolute differences to the combined assessed stratum sizes. With capacity for 25% of people, compare a random offer with giving those places to the older group or the higher-pressure group, assuming average benefit within each stratum. Report both what a common source ratio predicts and what the trial arm risks imply, in dementia diagnoses per 1,000 eligible. Sampling and ascertainment limit these retrospective allocations. Also report achieved pressure, medication exposure, mortality, falls, symptomatic hypotension, the dementia-or-death endpoint, sensitivity to missing assessments and available daily-function results.
