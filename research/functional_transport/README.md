# Can an earlier daily-function score identify who needs a follow-up after home exercise?

When 15 of 30 exercise or usual-care participants could be reassessed, the original ParticleGAN forecast found **8 of 17 documented shortfalls**. Prioritizing worse earlier function found 9. The most accurate simple score forecast had a mean absolute error of 5.7 ADCS-ADL points, compared with 7.5 for ParticleGAN.

Continue to measure daily activities after the exercise program. A score from the patch cohort did not reliably identify who would decline after training ended. The observed exercise contrast supports a larger functional follow-up study with caregivers and longer observation.

## Treatment and measured function

The source was a Korean, open-label rivastigmine patch cohort. Of 300 enrollees, 198 appeared in the published efficacy workbook. Week-24 outcomes include last observations carried forward where applicable. Neither treatment allocation nor change in that cohort can establish a patch effect. [Park et al. and data](https://doi.org/10.1371/journal.pone.0182123)

The independent German pilot randomized 30 people with mild-to-moderate Alzheimer’s disease on stable medication, each with a participating caregiver. The intervention was seated leg exercise for 30 minutes three times weekly for 12 weeks. Function was assessed 12 weeks after the program ended. Among those assessed, 4/12 exercise participants and 13/14 usual-care participants had a lower ADCS-ADL score than at baseline. Three additional exercise recipients and one control lacked this assessment. Even if all three missing exercise participants declined and the missing control maintained function, the sample difference still favors exercise by 40 percentage points. A four-point or larger decline occurred in 3/12 versus 11/14. This small trial supports tracking daily function after exercise and has limited information on uncommon harms. [Holthoff et al. and data](https://doi.org/10.1371/journal.pone.0121478)

## What a follow-up service could detect

The measured shortfall was a lower ADCS-ADL score at week 24 than at baseline. For interpretation, one point can change a person’s recorded decline status. We froze the half-capacity ranking before extracting the target outcomes for scoring. The records had already been public. Training used the source cohort alone. No participant contributed to both cohorts. Treatment assignment was excluded from the model. A ranking determines who would be called in this exercise. The study did not randomize reassessment or measure a benefit caused by making the call. [Frozen order](https://github.com/difflabai/alz-perturb-gan/commit/a0bfe26) · [Protocol](PROTOCOL.md)

| Forecast | Endpoint error, ADCS-ADL points | Found | Known missed | Maximum missed if all unassessed unknowns had a shortfall |
| --- | ---: | ---: | ---: | ---: |
| ParticleGAN primary | 7.49 | 8 | 9 | 11 |
| ParticleGAN challenger | 7.49 | 8 | 9 | 11 |
| Earlier measurement | 5.69 | 8 | 9 | 11 |
| Earlier measurement plus mean change | 5.91 | 8 | 9 | 11 |
| Linear regression | 6.35 | 8 | 9 | 11 |
| Empirical kernel | 7.38 | 8 | 9 | 11 |
| Source mean | 10.44 | 8 | 9 | 11 |
| Worse earlier function first | — | 9 | 8 | 10 |

The primary order needed 24, 27, 29 assessments to capture 80%, 90% and all recorded shortfalls, respectively. Worse earlier function first needed 25, 28, 30. These workload figures are specific to the observed participants. 26/30 had paired measurements for absolute-error scoring. The clinical analysis retains all randomized arms and reports missing-status bounds. [Allocation counts](allocation.csv) · [Arm contrasts](decision.json) · [Alternative functional outcomes](secondary.csv) · [Workload](workload.csv)

## Does anchoring to measured function improve transport?

After seeing the initial COPD error, we tested a correction in all three diseases. The ordinary model averages generated follow-up measurements from people with similar starting scores. The corrected version instead averages their changes, then adds that change to the target participant’s observed starting score. We kept the generated pairs, kernel, seeds and training formulation fixed. Applied to this original target, the correction gave an error of **6.37 ADCS-ADL points**, compared with 7.49 before correction. Reversing which cohort trained the model gave **6.72** with the correction and 9.18 without it. Both cohorts had been examined before this additional test.

| Readout | Original direction MAE | Reverse direction MAE | Original direction found / observed shortfalls in the paired subset |
| --- | ---: | ---: | ---: |
| ParticleGAN | 7.49 | 9.18 | 8/17 |
| ParticleGAN, anchored | 6.37 | 6.72 | 8/17 |
| Challenger, anchored | 6.37 | 6.72 | 8/17 |
| Empirical kernel | 7.38 | 7.17 | 8/17 |
| Empirical kernel, anchored | 6.20 | 7.44 | 8/17 |
| Linear regression | 6.35 | 7.58 | 8/17 |
| Earlier measurement plus mean change | 5.91 | 7.45 | 8/17 |

The middle 90% of measured starting scores in the source cohort spanned 34.9–73.2. The corresponding generated interval was 33.9–72.5 after pooling equal draws from the two seeds. It contained 26 of 30 measured external starting scores, compared with 27 inside the source cohort’s interval. [Observed and generated starting-score distributions](support.csv)

Each direction trains four fits on paired observations. At 300, 1,000 and 3,000 updates, the original fits’ average distances between the generated and training means in standardized units were 0.061, 0.066 and 0.086. Both transport settings gave the same primary-direction predictions to the recorded precision. Reversing the cohorts changes the population, intervention and follow-up setting. Numerical agreement across seeds and settings is a reproducibility check. Sampling intervals use actual participants. Neither direction estimates an individual treatment effect. [Both directions](anchor_scores.csv) · [Paired bootstrap error differences](paired_errors.csv) · [Source and target measurement ranges](coverage.json)

## Reproduction

Use the participant-outcomes environment with the published study readers. The protocol uses the released ParticleGAN 0.16.2 wheel, the exact ALZ Unified v17 formulation, two settings, seeds 22 and 251 and 3,000 updates per fit. The downloaded public study data are checked against their recorded SHA-256 values. Committed input projections allow the primary predictions to be reproduced without the target follow-up measurements. The workbook and data links above identify the original investigators. [Input definitions and hashes](design.json) · [Formulation](../patient_outcomes/formulation.json)

```sh
python -B research/functional_transport/forecast.py
python -B research/functional_transport/anchor.py freeze
python -B research/functional_transport/anchor.py score
python -B research/verify_formulation.py --check-pypi
python -B research/replay_treatment.py
```
