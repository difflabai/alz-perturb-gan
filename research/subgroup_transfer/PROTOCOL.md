# APOE ε4 and MRI-detected ARIA-E

Use CLARITY AD lecanemab versus placebo (18 months) for development and TRAILBLAZER-ALZ 2 donanemab versus placebo (76 weeks) for evaluation. Use the randomized blinded period and participants with reported allele counts. The endpoint is any imaging-detected edema or effusion, including asymptomatic events. Keep the separate randomized dosing comparison from TRAILBLAZER-ALZ 6 outside model selection.

Use the earlier randomized trial for all fitting. Evaluate the published later trial once with equal weight for each baseline subgroup. This is retrospective external validation. The later publication was available during study design. Its outcomes enter only the scoring step. No source and target participant records are linked.

Encode each source trial's binary outcome histogram exactly. Within each arm and subgroup use the reported numbers of events and nonevents. Expanding histogram counts for the existing training adapter preserves their frequencies and supplies no additional patient characteristics. Fit one scalar outcome (−1, +1) conditional on the combination of subgroup and randomized arm. Use the shared [ALZ Unified v17 formulation](../patient_outcomes/formulation.json), both fixed seeds and both variants, 3,000 updates per fit. With inference jitter 0.25, estimate each event probability as the fraction of 4,096 draws above zero, then average the two seeds per variant. Measure training error at 300, 1,000 and 3,000 updates without selecting a checkpoint.

Compare both ParticleGAN variants with two empirical forecasts, the observed source rate for each arm and subgroup and the observed source rate for each arm pooled over subgroups. Primary error is the mean absolute difference between forecast and reported active-minus-comparator risk differences across target subgroups, in percentage points. Also report mean absolute error across the individual arm risks. A small contrast error can mask inaccurate forecasts of both arm risks. Report all methods. One independent target trial cannot establish general superiority, within-person treatment benefit, or a policy's clinical value.

## Null-effect diagnostic

After the source models produced nearly identical risks in several arms, add a diagnostic with both arms assigned the same observed source rate in each subgroup. Its predicted treatment difference is exactly zero. Report it alongside the originally specified forecasts.
