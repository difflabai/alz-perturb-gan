# Does daily function persist after a 12-week home exercise program?

At week 24, 8 of 15 people assigned home exercise and 1 of 15 assigned usual care had a documented daily-function score at least as high as at baseline. Four final assessments were missing. Seven exercise participants and one usual-care participant preserved daily function at both the end of training and the later visit.

## What the participants experienced

The Holthoff pilot enrolled people with mild to moderate Alzheimer’s disease, stable medication and a participating caregiver. The program provided three 30-minute seated leg-training sessions per week for 12 weeks. The outcome here is the caregiver-rated ADCS-ADL total at week 24. Preservation means the person scored at least their own pretreatment total. Among the 12 exercise and 14 usual-care participants with complete records, mean change from baseline was +0.83 and −7.00 points, respectively. A regression using only pretreatment ADCS-ADL for adjustment estimated a 7.88-point between-arm difference at week 24 (HC2 95% interval 3.62 to 12.14). Differential loss to follow-up can affect the complete-case estimate. [Trial, Table 2 and supplementary data](https://doi.org/10.1371/journal.pone.0121478) · [Computed estimates](clinical.json)

For documented preservation in the randomized arms, the difference was +46.7 percentage points (95% interval +13.9 to +69.2). Assigning all unknown outcomes in opposite directions produces a difference of +40.0 to +66.7 points at the observed sample sizes. Of the ten exercise participants who met the goal at week 12, seven met it at week 24, one fell below and two had no final assessment. Of the five usual-care participants who met the goal at week 12, one maintained it and four fell below. These are post-randomization transitions and the pilot was too small to establish rare harms. The outcome measures everyday function over six months. [Visit transitions](transitions.csv) · [Randomized denominators and missingness](arm_outcomes.csv)

FINALEX also observed less decline in daily function during a year of tailored home exercise among people with Alzheimer’s disease living with a spouse. In the larger DAPA trial, a different program in a wider dementia population did not improve activities of daily living and had four serious exercise-related adverse events. Program type, care support and supervision matter when applying the pilot. [FINALEX](https://jamanetwork.com/journals/jamainternalmedicine/fullarticle/1678811) · [DAPA](https://doi.org/10.1136/bmj.k1675)

## Can a forecast identify people likely to fall short?

We forecast the risk of missing the functional goal using the week-12 activity score and its distance from the person’s pretreatment score and the assigned treatment arm. Three folds held out whole people. All fitting, scaling and estimation of change distributions used the other two folds. The two ParticleGAN variants and the empirical reference learned how much the measurement typically changes within each arm. Logistic regression also used the person’s current distance to the goal. All 30 eligible participants received forecasts. The Brier score uses the 26 with follow-up outcomes. Lower scores indicate more accurate probabilities. [Prespecified design](PROTOCOL.md) · [Scores by held-out fold](fold_scores.csv)

The primary ParticleGAN Brier score was 0.0733. Distribution of observed changes by arm had the lowest mean score (0.0726). The primary model did not beat both statistical references in every fold and overall. At a review capacity of one in three, each method selected the highest-risk participants in each fold, rounding the number of places up. Missing future assessments are counted explicitly among those selected. Tied forecasts use an outcome-independent ordering.

| Forecast | Brier score | People flagged | Documented shortfalls captured | Missing outcomes among flagged |
|---|---:|---:|---:|---:|
| Current measurement carried forward | 0.2308 | 12 | 9 of 17 | 2 |
| Distribution of observed changes by arm | 0.0726 | 12 | 11 of 17 | 1 |
| Ridge logistic regression | 0.1019 | 12 | 11 of 17 | 1 |
| ParticleGAN primary | 0.0733 | 12 | 11 of 17 | 1 |
| ParticleGAN challenger | 0.0766 | 12 | 11 of 17 | 1 |

The primary model’s yield among people flagged ranges from 91.7% to 100.0% depending on outcomes missing among those selected. This is an estimate of how many flagged participants fell short. No trial randomized extra follow-up on the basis of these scores, so there is no measured benefit from acting on a flag. Allowing each missing final outcome to take either value, the primary model’s mean Brier error minus the empirical reference ranges from -0.003 to +0.005 across everyone eligible. Negative values favor ParticleGAN. These missing-outcome bounds condition on the fitted forecasts and omit sampling uncertainty. Three overlapping training samples from one trial provide internal validation only. [Bounds for paired prediction errors](missing_score_bounds.csv) · [Flag counts by fold](review_folds.csv) · [Overall results](overall.csv)

## Reproduce

This study uses ParticleGAN 0.16.2 and the identical ALZ `unified_v17` formulation. The primary and challenger each use seeds 22 and 251 with 3,000 updates in each of three folds. Each seed supplies 512 changes per treatment arm. The public trial files are fetched and checked by SHA-256. The repository stores training receipts and hashes of the out-of-fold forecast series. [Release](https://pypi.org/project/particlegan/0.16.2/) · [Formulation](../patient_outcomes/formulation.json) · [Saved fits](fits) · [Forecast receipts](forecast_receipts.csv)

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
python research/replay_treatment.py
```

For one fresh fit run `python research/functional_followup/train.py fit 0 primary 22` in the pinned environment with single-threaded CPU math. The full replay checks all twelve fits and regenerates the ten study outputs.
