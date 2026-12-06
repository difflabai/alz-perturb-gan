# Does home leg exercise preserve cognition or everyday function in Alzheimer’s disease?

Home leg exercise and usual care both saw worse average cognitive scores over 12 weeks. Seven of 15 people assigned exercise maintained both cognition and daily function, compared with two of 15 assigned usual care. This exploratory result comes from one small trial.

## What participants experienced

Holthoff and colleagues randomized 30 people with Alzheimer’s disease to a seated movement trainer at home for 30 minutes three times a week or to usual care. All 30 were assessed at 12 weeks. The archived cognitive total includes delayed word recall. We reconstructed it from its items and also calculated the 11-domain score with delayed recall omitted. The 12-item scores worsened by 0.76 versus 1.36 points and the 11-domain scores worsened by 0.82 versus 1.89. Delayed recall errors fell by 0.07 versus 0.53. The cognition endpoint was selected retrospectively from the shared file. [Holthoff trial and participant file](https://doi.org/10.1371/journal.pone.0121478) · [Score reconstruction](clinical.py)

Daily function on the ADCS-ADL improved by 1.80 points on average in the exercise group and declined by 3.07 in usual care. Ten versus five people maintained or improved daily function. Three of those in each arm had worse 11-domain cognition. The exploratory difference in maintaining both scores was 33 percentage points (95% CI 0.5 to 58.5). Small groups, multiple endpoints and short follow-up limit what the result says about preservation of memory or independence. [Paired outcomes](clinical.csv) · [Exploratory responder contrasts](responder_contrasts.csv)

The 494-person DAPA trial tested a different, more intensive exercise program in mild-to-moderate dementia. At 12 months cognition was 1.4 ADAS-Cog points worse on average with exercise (adjusted 95% CI 0.2 to 2.6 worse). Four serious exercise-related events included two injurious falls. For a person seeking to regain a specific daily task, the GREAT trial directly tested individualized, goal-oriented cognitive rehabilitation. After ten home sessions, three-month self-rated goal attainment improved by 2.57 points versus less than one with usual care, with corroborating carer ratings. Evidence of benefit was specific to trained activities. [DAPA randomized trial](https://www.bmj.com/content/361/bmj.k1675) · [GREAT randomized trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC6593854/)

## Can baseline prediction improve the treatment comparison?

Ridge regression had the lowest held-out prediction error, 5.96 versus 6.35 ADAS-Cog points for ParticleGAN. Ridge regression gave the smallest standard error for the treatment comparison (2.24 versus 2.39). Both ParticleGAN settings produced the same forecasts at the recorded precision. Neither passed the predeclared rule. Each participant’s forecast used the baseline endpoint and one additional baseline measure from that person, with all model parameters fitted on the other fold’s participants. The model learned change without treatment assignments. All forecasts were frozen before scoring. The two fits per setting used seeds 22 and 251. Each ran 3,000 updates on ParticleGAN 0.16.2 with the ALZ Unified v17 recipe and adapter. These are participant splits within a single trial. [Protocol](PROTOCOL.md) · [Frozen forecasts and weights](https://github.com/difflabai/alz-perturb-gan/commit/4291ca5a328fc020aeef8290e02918cb4fcce35c) · [Results by fold](folds.csv)

In the table, prediction error (RMSE), benefit and standard error (SE) are in ADAS-Cog points. Positive contrasts favor the add-on. The residual contrasts and 95% intervals treat the forecasts as fixed. ANCOVA fits a common baseline slope and uses an HC3 standard error. It does not supply an independent prediction for a held-out participant.

| Method | RMSE | Benefit (95% CI) | SE | Analyzable per arm, normal / t |
| --- | ---: | ---: | ---: | ---: |
| Unadjusted follow-up | — | 0.49 (-10.93 to 11.91) | 5.54 | 401 / 402 |
| Change from baseline | 6.26 | 0.60 (-4.18 to 5.38) | 2.33 | 71 / 72 |
| Training-fold mean change | 6.29 | 0.70 (-4.18 to 5.57) | 2.38 | 74 / 75 |
| Ridge regression | 5.96 | 1.35 (-3.23 to 5.94) | 2.24 | 66 / 67 |
| Observed-data kernel | 6.34 | 1.37 (-3.52 to 6.26) | 2.38 | 75 / 76 |
| ParticleGAN primary | 6.35 | 1.28 (-3.62 to 6.18) | 2.39 | 75 / 76 |
| ParticleGAN challenger | 6.35 | 1.28 (-3.62 to 6.18) | 2.39 | 75 / 76 |
| Baseline ANCOVA (HC3) | — | 0.61 (-4.44 to 5.66) | 2.46 | — |

The final column assumes equal allocation, two-sided 5% testing and 80% power for a 3-point cognitive difference. The pilot gives 75 per arm from the ParticleGAN-adjusted variance under the normal approximation. Its conditional 95% bootstrap range is 28 to 124 after resampling participants within each arm 4,000 times. It excludes uncertainty from fitting in new participants, changes between trials and attrition. The DAPA planning SD of 7.8 gives 107 analyzable people per arm for 3 points, or 160 for its own 2.45-point target, using equal allocation and the normal approximation. DAPA used the 11-item scale, longer follow-up and a different design. Its baseline-score SD is a sensitivity assumption for this pilot’s 12-item endpoint. [Pilot-based counts](planning.csv) · [Published design assumptions](https://www.ncbi.nlm.nih.gov/books/NBK500557/) · [Reference calculations](reference_planning.csv)

## Reproduce

From the repository root, install the study dependencies and run the commands below. The projection fetches the checksum-verified public source and stores participant records under the ignored local input directory. The freeze step loads the eight saved fits. For a fresh fit, run `train.py fit FOLD SETTING SEED` in place of the freeze step for each fold (0 or 1), setting (primary or challenger) and seed (22 or 251), then run the freeze step.

```sh
python -m pip install -r research/meaningful_change/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B research/prognostic_adjustment/project.py
python -B research/prognostic_adjustment/train.py freeze
python -B research/prognostic_adjustment/evaluate.py
python -B research/prognostic_adjustment/clinical.py
python -B research/prognostic_adjustment/linked.py
python -B research/verify_formulation.py --check-pypi
```
