# Who would an extra follow-up reach?

**Do not assign follow-up from these models.** At a fixed budget, ParticleGAN 0.18.0 never reached more people who missed a study goal than logistic regression on the same predictors. Forecasting change also tended to favor people starting with better function or fewer symptoms. That is a poor substitute for assessing who needs support. Keep usual care and follow-up available to everyone.

![Observed shortfalls reached and missed in each of the three cohorts at the same simulated review budget](review.png)

We simulated one extra review slot per three held participants, rounded up within each group. Nobody received a call in this analysis. Each prediction uses baseline information, with the assigned program included in COPD. The training sample excludes the people being scored. These are secondary analyses in previously studied cohorts. They cannot show whether a review would help, or choose a treatment.

[Protocol](PROTOCOL.md) · [Locked predictions by hash](https://github.com/difflabai/alz-perturb-gan/blob/89456b8/research/treatment/monitoring/freeze.csv) · [Secondary questions](SECONDARY.md) · [Replay](REPLAY.md)

## How many shortfalls were reached?

| Study | People falling short | Review slots | Random expectation | ParticleGAN | Logistic | Difference per 100 calls [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Alzheimer’s | 116/198 | 66 | 38.7 | 44 | 46 | −3.0 [−11.2, +7.3] |
| Osteoporosis | 79/201 | 68 | 26.8 | 41 | 47 | −9.2 [−18.5, +1.0] |
| COPD | 30/51 | 20 | 11.7 | 19 | 19 | 0 [−10, +10] |
| Same COPD sample with slots split by arm | 30/51 | 20 | 11.7 | 17 | 17 | 0 [−10, 0] |

Counts use a fixed hash to resolve ties. Differences average over ties. In bone the model would reach 40 to 42 cases depending on which tied scores were selected, averaging 40.75. The [paired intervals](comparisons.csv) use 5,000 resamples of whole identifier blocks in Alzheimer’s and people in the other studies, preserving held groups and COPD treatment arms. They fix the fitted models. They cannot quantify uncertainty about new settings, retraining or causal effects.

The test required at least ten extra cases reached per 100 calls versus the best simple rule, better probabilities, positive lower limits for yield and Brier improvement and confirmation across settings. All three missed. The primary Brier scores were 0.242, 0.257 and 0.138, compared with 0.231, 0.199 and 0.119 for logistic regression, respectively. Lower is better. Log loss also favored logistic regression in all three. [Full results by study, group and budget](review.csv)

## What would these rules miss?

These [additional checks](secondary.py) use exactly the people on each simulated list. The outcomes were already known. See [case counts](cases.csv), [mean measurements](levels.csv) and [overlap between methods](overlap.csv).

### Alzheimer’s disease

[Park et al.](https://doi.org/10.1371/journal.pone.0182123) followed people using a rivastigmine patch. We used starting ADAS-Cog, ADCS-ADL and MRI group to predict any worsening of cognition or daily function. We kept each of 20 identifier prefixes intact as a proxy for study site. On the original 99-person test group, 24 of 33 slots reached someone with worsening. On the reverse split the count was 20 of 33. Logistic regression reached one additional person each way.

- Of 35 people with worsening on **both** measures, ParticleGAN reached 11. A two-score logistic model without MRI group reached 19. Of 74 with worse daily function, the counts were 26 and 34.
- The ParticleGAN list had **better** daily function on average, both initially (65.9 vs 56.0) and at follow-up (65.5 vs 57.0). Those left off the list also had worse mean cognitive scores at both times. Better scores at baseline leave more room to decline. The two-score comparator also selected people with better mean daily function.
- Only 27 of 64 people with a recorded adverse event were on the ParticleGAN list. The data omit 102 enrollees, can include carried-forward assessments, and lack a concurrent control. Even a small measurement change counts. [Label and tolerability review](../rivastigmine/README.md) · [Earlier study of the same people](https://github.com/difflabai/alz-perturb-gan/pull/90)

### Osteoporosis

[Marozik et al.](https://doi.org/10.1371/journal.pone.0221511) selected women with more than 3.1% lumbar density loss or gain during bisphosphonate treatment. Predict loss with six baseline variants. Train in Lithuania to score Belarus and vice versa. The simple logistic model reached 20 of 36 losses in Belarus and 27 of 43 in Lithuania. The primary ParticleGAN reached 19 and 22. The [earlier tuned rule](https://github.com/difflabai/osteoporosis-perturb-gan/blob/87f10f2/research/treatment/pharmacogenetics/README.md) also reached 20 and 27.

The tuned rule captured 25 of 46 observed femoral-neck decreases versus 23 for ParticleGAN. **62 of the 201 women lacked a paired femoral reading**, including 23 on the ParticleGAN list. Any second-site decrease counts here, regardless of scan precision. This is the same spine-selected group, with differing treatment durations. Replicate the fixed six-variant score across the full range of bone-density changes. We cannot infer fracture risk, safety or which drug to choose.

### COPD

[Lai et al.](https://doi.org/10.1371/journal.pone.0349597) randomized older adults with stable COPD to two exercise programs. We predicted failure to improve both walking distance by 25 m and COPD Assessment Test (CAT) score by two points. We used baseline walk, CAT and program and held out individuals in five groups. [The original trial analysis](https://github.com/difflabai/copd-perturb-gan/blob/96a4729/research/treatment/activity/README.md) addresses the randomized contrast.

- The apparent 19/20 yield reflects both program and symptom score. **18 slots went to controls.** The model and logistic regression chose 19 people in common. Both missed ten of the same shortfalls.
- Reserving ten slots per arm, the ParticleGAN list included all four people who started with fewer than two CAT points to lose. Mean CAT at follow-up was 1.7 among those selected and 4.6 among the rest. Lower means less impact. Follow-up walk distances averaged 350.0 vs 349.6 m. The high yield does not identify a group with greater symptom burden.
- Adding a six-point breathlessness requirement to walking and CAT makes 50 of 51 people fall short. Reaching 20 such cases in 20 slots would say little. The trial arms differed in exercise time. Seven withdrawals lack outcomes. Smoking histories and a systematic harms assessment are missing. We cannot infer an effect specific to smoking-related lung damage.

## What did the latest release change?

The [54 fits](fit_checks.csv) used ALZ Unified v17, two seeds and 3,000 steps, including a half-size training check. At 300, 1,000 and 3,000 steps the full-sample counts were 47, 46 and 44 for Alzheimer’s, 42, 45 and 41 for bone, and 13, 19 and 19 for COPD. Half-size training at 3,000 steps gave 39, 35 and 17. We retained the chosen step. Both seeds on the original Alzheimer’s split matched the archived 0.16.2 forecasts to ten decimals.

The two settings in [the active formulation](../formulation.json) produced **identical results**. [All 54 matched checkpoint comparisons](matched.csv) across 18 pairs of full-training fits had identical generator, critic, prior, draw and probability values. Seeds and checkpoints do not add people. [The small synthetic test](why_same.py) confirms that the two parameter pairs reached the loss object. For widths 4 and 7 as used here, the released trainer took its pullback path, with zero critic slack weight and no calls to the generator loss using those parameters. The same happened at width 8. At width 17 the path changed and draws differed. This explains why we count the two variants once. [Trace](routes.csv) · [Version and wheel checks](https://github.com/difflabai/copd-perturb-gan/blob/53cb01e/research/treatment/MODELS.md)

The [research note for collaborators](share.md) gives the practical design implication. Reassess current need independently from change and measure the effect of offering extra help in a separate randomized comparison before adopting any rule.
