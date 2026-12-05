# Can baseline measurements sharpen an exercise trial’s estimate of daily function?

In a 30-person randomized trial, home exercise preserved more daily function than usual care at 12 weeks. Using each person’s baseline ADCS-ADL score reduced uncertainty substantially. ParticleGAN had a held-out RMSE of 6.32 points, compared with 4.53 for baseline score carried forward.

## What happened to daily function

All 30 participants had baseline and week-12 ADCS-ADL totals. The exercise arm started at 61.13 points and ended at 62.93. Usual care started at 59.53 and ended at 56.47. The between-arm difference in change was **4.87 points** (approximate 95% CI 1.95 to 7.78). Using the week-12 score alone gave 6.47 points (−1.62 to 14.55). The original longitudinal analysis reported 4.89 points (2.30 to 7.48) at week 12. The raw, change-score and longitudinal estimates use different adjustments. Four week-24 ADCS-ADL totals were missing. [Holthoff et al., Table 2 and supplementary data](https://doi.org/10.1371/journal.pone.0121478)

The intervention was three 30-minute sessions of seated, assisted or resistive leg exercise each week for 12 weeks. Participants had mild to moderate Alzheimer’s disease, were on stable medication and enrolled with a family caregiver. All 15 intervention participants completed the minimum training exposure. An exploratory check of three basic activity items found a lower walking, toileting or bathing score at week 12 in 2/15 people assigned exercise and 5/15 assigned usual care. No participant had a lower walking item score. With 15 people per group, these counts give limited information about any one activity. The released efficacy data do not characterize uncommon harms. [Trial methods and participant flow](https://pmc.ncbi.nlm.nih.gov/articles/PMC4401690/) · [Item-level audit](scores.json)

## Independent evidence for treatment choice

FINALEX randomized 210 home-dwelling people with Alzheimer’s disease living with a spousal caregiver. Over one year, those assigned twice-weekly tailored home exercise declined 7.1 points on the Functional Independence Measure, compared with 14.4 points on usual community care. That is a 7.3-point difference in mean decline. FINALEX used a different intervention and scale. Its result supports a functional goal for sustained, tailored home exercise in that population. [FINALEX randomized trial](https://jamanetwork.com/journals/jamainternalmedicine/fullarticle/1678811)

DAPA tested a different exercise program in 494 people with mild to moderate dementia. The investigators did not find a benefit in activities of daily living or cognition and recorded four serious adverse events related to exercise. The practical decision is whether a specific program preserves a person's daily function with acceptable burden and harms. These trials provide little basis for predicting an individual's response or claiming reversal of Alzheimer’s disease. [DAPA randomized trial](https://doi.org/10.1136/bmj.k1675)

## Prediction and treatment-effect precision

Between-arm differences are in ADCS-ADL points. Positive values favor exercise on this scale.

| Forecast used for adjustment | Held-out RMSE | Adjusted difference | Approximate 95% interval | Standard error |
| --- | ---: | ---: | ---: | ---: |
| Unadjusted comparison | — | 6.47 | −1.62 to 14.55 | 3.94 |
| Baseline score carried forward | 4.53 | 4.87 | 1.95 to 7.78 | 1.42 |
| Training-fold mean | 11.18 | 6.34 | −1.98 to 14.67 | 4.05 |
| One baseline measure | 4.74 | 5.40 | 2.39 to 8.42 | 1.47 |
| Two-variable ridge regression | 4.70 | 5.26 | 2.25 to 8.28 | 1.47 |
| Empirical kernel regression | 6.48 | 6.28 | 1.89 to 10.66 | 2.14 |
| Unified v17 primary | 6.32 | 5.95 | 1.64 to 10.25 | 2.10 |
| Unified v17 challenger | 6.32 | 5.95 | 1.64 to 10.25 | 2.10 |

The lowest standard error among simple adjustments was 1.42 with baseline score carried forward, compared with 2.10 using the primary neural model. A supplementary conventional ANCOVA that adjusts for the baseline endpoint in the randomized comparison estimated 4.93 (1.95 to 7.91, HC2 interval). The primary metric was held-out prediction error. The precision of the group contrast is a separate outcome. [Computed estimates and diagnostics](scores.json)

Baseline score carried forward had the lowest error among the simple references. Primary minus reference RMSE was 1.796 (paired whole-person bootstrap 95% interval 0.858 to 2.823). Neither setting met the frozen criterion of at least 10% lower error with an upper difference bound below zero. The two transport settings produced the same forecasts to the stored precision. The interval treats the fitted forecasts and selected comparator as fixed. [Frozen protocol](PROTOCOL.md) · [Scores](scores.json)

## Reproduce the participant-held-out analysis

Five folds held out entire participants. The model learned a joint distribution of two baseline measurements and the follow-up outcome from the other four folds, pooling both arms. A fixed Gaussian kernel conditioned generated draws on each held-out participant’s baseline. Shared preprocessing used training values only. The models had no access to allocation when producing prognostic predictions. Neither the neural score nor the classical adjustments estimate individual treatment effects. [Training code](model.py) · [Comparisons](performance.py)

All 20 fold-specific models used the pinned ALZ Unified v17 formulation on ParticleGAN 0.16.2. Each fold had two seeds (22 and 251) and both transport settings (epsilon/rho 0.35/6 and 0.45/7.5), each trained for 3,000 updates. The generator, critic and particle learning rates were 0.014, 0.021 and 0.0406, with 0.15 training jitter and 0.25 draw jitter. The stored metadata include patient counts, input hashes, three training-only diagnostics and held-out prediction hashes. [Exact formulation](../patient_outcomes/formulation.json) · [Checkpoint records](fits) · [ParticleGAN release](https://pypi.org/project/particlegan/0.16.2/)

From the repository root, use a clean Python 3.11 environment. The data loader downloads the public source to a local cache and verifies its SHA-256. Set `PARTICIPANT_SOURCE_CACHE` to choose the cache directory. The check perturbs held-out outcomes and reverses treatment labels to verify separation. Replay verifies all checkpoint forecasts and regenerates the scores. Add `--refit` to retrain all 20 models.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
python research/participant_outcomes/check.py
python research/participant_outcomes/reproduce.py
```
