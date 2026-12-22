# Who left the study? The numbers behind the report

[What changed for the drugs](COMPLETION.md) · [How to reproduce this](COMPLETION_METHODS.md) · [All trial decisions](completion/review_queue.csv)

Of 92 fixed comparisons, 72 had usable registry counts. Published reports added 1. That left 19 without a comparable answer. A blank entry never counts as zero.

Reason for missing counts | Trials
--- | ---
No separate adverse-event reason | 18
Unmatched comparison | 1

## Where the earlier flags missed a difference

Our earlier flags came from deaths, serious events or a recorded concern. Here we count trials with extra exits attributed to adverse events in the first group. The second set of rows requires even the low end of the 95% interval to reach the cutoff. These are prompts to look closer, including when the difference is uncertain.

Measure per 100 | Cutoff | Reached it | Flagged earlier | Missed
--- | --- | --- | --- | ---
Estimate | 1 | 42 | 28 | 14
Estimate | 2 | 31 | 19 | 12
Estimate | 5 | 16 | 11 | 5
Lower limit | 1 | 13 | 8 | 5
Lower limit | 2 | 7 | 6 | 1
Lower limit | 5 | 4 | 4 | 0

Trial | First drug | Extra exits per 100 (95% interval) | Missing earlier counts
--- | --- | --- | ---
[NCT03444870](https://clinicaltrials.gov/study/NCT03444870?tab=results) | gantenerumab | +4.37 (+2.08 to +6.89) | —
[NCT02956486](https://clinicaltrials.gov/study/NCT02956486?tab=results) | elenbecestat | +3.37 (+1.35 to +5.42) | —
[NCT04770220](https://clinicaltrials.gov/study/NCT04770220?tab=results) | valiltramiprosate | +5.51 (+1.20 to +10.53) | —
[NCT05310071](https://clinicaltrials.gov/study/NCT05310071?tab=results) | aducanumab | +3.40 (+1.17 to +5.37) | —
[NCT00423085](https://clinicaltrials.gov/study/NCT00423085?tab=results) | rivastigmine | +6.09 (+1.09 to +11.18) | deaths
[NCT03443973](https://clinicaltrials.gov/study/NCT03443973?tab=results) | gantenerumab | +2.77 (+0.83 to +4.92) | —
[NCT04488419](https://clinicaltrials.gov/study/NCT04488419?tab=results) | fosgonimeton | +5.23 (+0.35 to +10.28) | —
[NCT00322153](https://clinicaltrials.gov/study/NCT00322153?tab=results) | memantine | +3.67 (−0.48 to +7.88) | deaths
[NCT04619420](https://clinicaltrials.gov/study/NCT04619420?tab=results) | posdinemab | +3.52 (−1.76 to +9.03) | —
[NCT02880956](https://clinicaltrials.gov/study/NCT02880956?tab=results) | tilavonemab | +2.97 (−2.63 to +9.24) | —
[NCT03061474](https://clinicaltrials.gov/study/NCT03061474?tab=results) | nicotinamide | +8.33 (−7.70 to +25.85) | —
[NCT03493282](https://clinicaltrials.gov/study/NCT03493282?tab=results) | CT1812 | +10.71 (−30.39 to +46.75) | —

These are the comparisons newly flagged at two. A missing earlier count means that part of our rule could not fire. A dash in the last column means both numeric inputs were present. Check the [exact groups and periods](completion/outcomes.csv), [coverage with both inputs](completion/screen.csv), [registry-only comparison](completion/coverage.csv) and [additional sources](completion/published.csv).

## What happened to the original picks?

Each slot keeps the original drug and comparator. We counted it only if the earlier benefit rule passed and the upper limit for extra exits was below the cutoff. A failed benefit test or a lower limit at least as high as the cutoff is a miss. Other cases are unresolved. These checks do not account for all harms.

Selection | Slots | Earlier signals | Both at 1 | Both at 2 | Both at 5 | Unresolved at 2
--- | --- | --- | --- | --- | --- | ---
ParticleGAN | 4 | 2 | 0 | 0 | 1 | 2
Measured tissue | 4 | 1 | 0 | 0 | 0 | 2
Compressed tissue | 4 | 1 | 0 | 0 | 0 | 2
Largest trials | 4 | 1 | 0 | 0 | 1 | 1

See [every pick and trial](completion/picks.csv) and [how often two lists choose the same drug in the same trial](completion/overlap.csv).

## Can serious events tell us how many people will leave?

Each method estimates the difference between groups in people leaving per 100. Error is the mean absolute distance from the recorded difference, averaged first within each drug group. Smaller is better. Missed and false calls count trials at two extra exits per 100. A positive error gap favors the comparison method. The ranges resample drug groups with predictions fixed.

The full test held out 39 groups covering 55 trials. 27 trials reached two extra exits per 100. ParticleGAN did not meet the rule for further testing.

Method | Error | Missed | False calls | ParticleGAN error minus this error (95% interval)
--- | --- | --- | --- | ---
ParticleGAN | 3.550 | 24 | 5 | —
Guess zero | 3.863 | 27 | 0 | −0.313 (−0.770 to +0.152)
Nearby measured trials | 3.547 | 22 | 5 | +0.003 (−0.060 to +0.063)
Line through zero | 3.908 | 27 | 1 | −0.358 (−0.919 to +0.107)
Copy serious events | 5.065 | 14 | 8 | −1.515 (−3.262 to −0.150)
Line through generated data | 3.965 | 27 | 2 | −0.415 (−1.038 to +0.083)
ParticleGAN without added noise | 3.601 | 20 | 5 | −0.052 (−0.236 to +0.105)
Break training pairs | 3.820 | 27 | 0 | −0.270 (−0.695 to +0.168)
ParticleGAN seed 22 | 3.570 | 24 | 5 | −0.021 (−0.074 to +0.024)
ParticleGAN seed 251 | 3.593 | 24 | 5 | −0.044 (−0.152 to +0.026)
ParticleGAN at 750 steps | 3.659 | 24 | 5 | −0.109 (−0.372 to +0.037)
ParticleGAN at 1,500 steps | 3.582 | 23 | 5 | −0.033 (−0.146 to +0.059)

Test | Trials | Groups | ParticleGAN error | Lowest comparison error | Comparison
--- | --- | --- | --- | --- | ---
Half of training groups | 55 | 39 | 4.178 | 3.863 | Guess zero
All training groups | 55 | 39 | 3.550 | 3.547 | Nearby measured trials
Closer match in periods | 8 | 7 | 5.854 | 3.786 | Copy serious events
Other periods | 47 | 35 | 2.996 | 3.023 | Nearby measured trials
Inside training range | 54 | 38 | 3.520 | 3.522 | Nearby measured trials
Outside training range | 1 | 1 | 4.660 | 4.517 | Nearby measured trials

The last four rows, where present, are subsets of the full test using the same predictions. Fewer than five drug groups gives too little information to judge performance. No observed large differences means we could not test the ability to catch them. See [the inputs](completion/pairs.csv), [estimates for each trial](completion/graded.csv), [all errors](completion/errors.csv) and [the effect of omitting each group from scoring](completion/omission.csv).

## Does matching group size help?

We also scored the same saved estimates where the serious-event and starting counts match in both groups. Equal numbers can still refer to different people or observation periods. This is an exploratory check made after inspecting the results.

Comparison | Trials | Groups | ParticleGAN error | Lowest comparison error | Comparison method | ParticleGAN misses
--- | --- | --- | --- | --- | --- | ---
All | 55 | 39 | 3.550 | 3.547 | Nearby measured trials | 24 of 27
Same group sizes | 21 | 17 | 4.711 | 4.617 | Nearby measured trials | 11 of 12
Different sizes | 34 | 24 | 2.564 | 2.616 | Nearby measured trials | 13 of 15

[Group sizes and results for every method](completion/group_sizes.csv) · [Source counts](completion/outcomes.csv)

## Additional reports checked separately

These cases were already known when we tested the saved models. Their measured totals count in the trial review above. They never enter training or the main model score. All columns after the drug show differences per 100.

Trial | Drug | Serious events | Observed exits | ParticleGAN | Line | Nearby trials
--- | --- | --- | --- | --- | --- | ---
[NCT01504854](https://clinicaltrials.gov/study/NCT01504854?tab=results) | resveratrol | +2.13 | −2.07 | +0.91 | +0.22 | +1.08

See the [additional test plan](COMPLETION_ADDITIONS.md), [published counts and time periods](completion/published.csv) and [estimates by split](completion/extra_predictions.csv).
