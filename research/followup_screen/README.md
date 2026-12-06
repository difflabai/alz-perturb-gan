# Can week-12 function identify who can skip a week-24 Alzheimer’s assessment?

Of 14 participants who had lost at least four points on the Alzheimer’s Disease Cooperative Study activities of daily living scale (ADCS-ADL) by week 24, eight had not yet crossed that threshold at week 12. Four of the 30 randomized participants lacked week-24 outcomes. The result supports retaining the caregiver assessment in studies of home exercise.

## What the treatment evidence shows

Holthoff and colleagues assigned 15 people to 12 weeks of seated home exercise and 15 to usual care. The week-24 endpoint compares caregiver-rated function with entry, 12 weeks after the scheduled exercise period ended. Four points is the research threshold used here. In the exercise group, 3/12 measured participants had this loss, compared with 11/14 in usual care. Allowing every missing result to go either way gives 3–6/15 and 11–12/15 respectively. These ranges cover missingness alone. The trial did not randomize whether to continue exercise at week 12. [Pilot trial and data](https://doi.org/10.1371/journal.pone.0121478) · [Counts by arm](arm_counts.csv)

An early cognitive score gave little reassurance about later independence. Of 13 participants whose Mini-Mental State Examination score was stable or improved at week 12, eight subsequently met the four-point functional endpoint, four did not and one had no follow-up score. Early function also missed later losses at other cutoffs. It missed 5/17 measured losses of at least one point and 6/8 losses of at least seven points. [Threshold comparisons](clinical_screens.csv)

FINALEX randomized 210 people with Alzheimer’s who lived with a spousal caregiver. After a year of tailored, twice-weekly exercise at home, average Functional Independence Measure loss was 7.1 points, compared with 14.4 under usual care and 10.3 with group exercise. Calendars recorded 83 falls in the home group versus 171 under usual care (1.35 versus 3.07 per person-year), with four fractures in each. This supports studying sustained, supported exercise with direct function and safety follow-up. The pilot’s short course and FINALEX’s yearlong program are distinct interventions. [FINALEX trial and safety table](https://jamanetwork.com/journals/jamainternalmedicine/fullarticle/1678811)

## Screening results in held-out participants

A person-level split yielded 14 development participants with both predictors and a recorded endpoint. We reserved 15 people for evaluation. Of these, 15 had both predictors, and 12 had both predictors and a measured outcome for probability scoring. We froze all predictions before the scoring step. Missing predictors trigger assessment. A predicted risk below 10% would omit a visit. With the direct rule, a negative early screen would omit it. [Frozen design](PROTOCOL.md) · [Forecast hashes at d4a74d5](https://github.com/difflabai/alz-perturb-gan/blob/d4a74d5/research/followup_screen/forecast_hashes.csv)

| Held-out rule | Proposed skips | Later events missed | Unknown outcomes among skips | Sensitivity lower limit | Negative predictive value lower limit | Brier loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Early threshold | 11 | 3 | 2 | 11.1% | 27.1% | 0.250 |
| Development event rate | 0 | 0 | 0 | 60.7% | — | 0.254 |
| Event rate by early screen | 0 | 0 | 0 | 60.7% | — | 0.182 |
| Penalized logistic regression | 0 | 0 | 0 | 60.7% | — | 0.086 |
| Observed-data kernel | 1 | 0 | 0 | 60.7% | 5.0% | 0.166 |
| ParticleGAN primary | 1 | 0 | 0 | 60.7% | 5.0% | 0.155 |
| ParticleGAN challenger | 1 | 0 | 0 | 60.7% | 5.0% | 0.155 |

The columns show **one-sided 95% lower confidence limits**. Sensitivity counts the share of later events flagged. Negative predictive value counts the share of skipped assessments without a later event. We treated every missing skipped outcome as an event and every missing flagged outcome as a nonevent for these limits. A dash means no assessments were skipped. The research criterion required both limits to reach 90%. Even a perfect record needs at least 29 independent observations in each denominator to pass. No rule qualified. [Observed and conservative counts](policies.csv) · [Early and later outcomes](transitions.csv)

Lower Brier loss indicates more accurate probabilities. Here logistic regression scored 0.086 and ParticleGAN scored 0.155. The paired difference (ParticleGAN minus logistic) was +0.068, with a participant-bootstrap 95% interval of +0.017 to +0.123. Both ParticleGAN settings produced identical risks on these participants. The bootstrap holds the fitted rules fixed. The split is internal to a previously studied public cohort. A policy that actually withheld assessment would need a prospective comparison measuring patient outcomes and burdens. [Probability scores](scores.csv) · [Frozen study decisions](decision.json)

## Reproduce from the repository root

```sh
python -m pip install -r research/functional_followup/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B research/followup_screen/project.py inputs
python -B research/followup_screen/train.py freeze
python -B research/followup_screen/project.py outcomes
python -B research/followup_screen/evaluate.py
python -B research/followup_screen/clinical.py
python -B research/verify_formulation.py --check-pypi
```

The input step verifies the public file by SHA-256 and masks the evaluation outcomes. The freeze step replays four saved fits and the five reference rules. To refit, run `python -B research/followup_screen/train.py fit SETTING SEED` after preparing inputs for each of `primary` and `challenger` with seeds 22 and 251, then freeze and evaluate. Each fit uses 3,000 updates under the shared ALZ Unified v17 formulation on ParticleGAN 0.16.2. The saved receipts include training participant counts, learning-curve measurements, optimizer rates and forecast digests. [Formulation](../patient_outcomes/formulation.json) · [Fit receipts and weights](fits/fold-1)
