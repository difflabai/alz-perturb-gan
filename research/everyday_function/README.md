# Does seated home exercise improve the quality of life people with Alzheimer’s report?

Holthoff and colleagues randomized 30 people with mild-to-moderate Alzheimer’s disease, all on stable dementia medication, to home exercise or usual care. Families helped participants use a seated leg movement trainer three times a week for 30 minutes for 12 weeks. All 15 assigned exercise completed at least 27 sessions. The quality-of-life comparison below uses week 24, 12 weeks after the prescribed program ended. QoL-AD ranges from 13 to 52, with higher scores indicating better quality of life. [Trial and participant data](https://pmc.ncbi.nlm.nih.gov/articles/PMC4401690/)

Thirteen of 15 exercise participants and 14 of 15 controls rated their own quality of life at week 24. Their mean scores were 37.9 and 38.4. The raw difference was −0.4 points (95% CI −3.9 to +3.0). Adjusting for the baseline patient rating gave **+1.5 points (−1.4 to +4.4)**. Allowing every missing patient rating to lie anywhere on its scale gives a sample difference from −4.7 to +3.1. The investigators attributed follow-up absences to hospitalization and caregiver death. The publication gives limited comparative safety information. [Arm denominators](arms.csv) · [Estimates and missing-rating bounds](clinical.json)

Family members independently rated the patient at week 24 for 12 exercise participants and 11 controls. The proxy-score difference was +3.4 points (−0.4 to +7.2). Among people with both ratings, patients rated themselves an average of 4.7 points higher than their proxy in the exercise arm and 7.1 points higher in usual care. Different respondents therefore give different estimates for the same person. Neither comparison establishes a lasting improvement in how the patient feels. [Paired-rater counts and means](arms.csv)

The 494-person DAPA trial tested a different aerobic and strength program in mild-to-moderate dementia of several causes. At six months, mean self-rated QoL-AD was 38.9 on exercise and 39.0 on usual care. At 12 months, it was 38.4 and 39.1. Both adjusted comparisons included zero. The trial reported four serious exercise-related events, including two injurious falls. A quality-of-life promise is a weak basis for adding exercise burden. A functional goal can be discussed and measured directly. [DAPA randomized trial, tables 3 and 4](https://doi.org/10.1136/bmj.k1675)

## Can a baseline-only model predict the follow-up score?

Within each randomized arm, a salted hash of the participant key assigned people to two held-out folds. We fit both ParticleGAN settings to the pooled baseline and follow-up scores of complete participants in the other fold. Each fit was blinded to treatment assignment. The kernel readout used 4,096 generated pairs per fit to estimate the follow-up score conditional on baseline. We averaged seeds 22 and 251 within each setting. The empirical kernel uses the same readout on observed training records. All reported errors use actual participants. Lower root mean squared error (RMSE) is better.

| Method | Fold 1 RMSE | Fold 2 RMSE |
| --- | ---: | ---: |
| Training mean | 5.07 | 4.36 |
| Baseline carried forward | 3.62 | 2.35 |
| Linear regression | 3.51 | 2.92 |
| Empirical kernel | 3.86 | 3.20 |
| Primary | 5.15 | 3.69 |
| Challenger | 5.15 | 3.69 |

Neither ParticleGAN transport setting beat all four simple methods in both folds. The lowest-error simple methods were linear regression in fold 1 and baseline carried forward in fold 2. Across the four matched seed-and-fold comparisons, 4 produced identical saved tensors when the transport settings changed. The primary model’s treatment-blinded residual contrast among 27 paired participants was -0.52 points, compared with -0.43 before adjustment. This cross-fitted contrast is exploratory. The clinical estimates above report their own sampling and missing-data uncertainty. [Protocol](PROTOCOL.md) · [Errors, coverage and absolute deviations](scores.csv) · [Residual contrasts](residuals.csv) · [Forecast hashes](prediction_hashes.csv) · [Training curves and weights](fits)

## Reproduce

Use the existing Python 3.11 [participant-outcomes environment](../participant_outcomes/requirements.txt), with the spreadsheet reader `openpyxl` for workbook sources. Run from the repository root. The trial reader downloads the published source, checks its SHA-256 and caches it under `PARTICIPANT_SOURCE_CACHE` when that variable is set.

```sh
python -B research/verify_formulation.py --check-pypi
python -B research/everyday_function/clinical.py
python -B research/everyday_function/score.py
```

To train one fit in a separate checkout, run `python -B research/everyday_function/forecast.py fit 0 primary 22`. The two folds, two shared transport settings and two seeds give eight fresh 3,000-update fits. The full treatment replay includes this study. [ALZ Unified v17 formulation](../patient_outcomes/formulation.json)
