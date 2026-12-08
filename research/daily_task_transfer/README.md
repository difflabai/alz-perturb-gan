# Can a baseline forecast guide caregiver interviews during activity practice?

With four early interviews for 16 people with dementia in an Irish community program study, ParticleGAN would have reached **one of three documented losses of daily function**. Interviewing those with the lowest baseline cognitive screens first would have reached two. Keep a direct caregiver assessment of daily function in studies of activity practice. This external test gives no basis to ration interviews by the model. [Frozen offers](forecasts.csv) · [Protocol](PROTOCOL.md) · [Irish individual records](https://doi.org/10.6084/m9.figshare.26502529.v1)

## What did the forecast add?

We restored eight Korean ParticleGAN 0.16.2 fits using the ALZ Unified v17 formulation and predicted functional loss from age and starting ADCS-ADL. All 136 training participants received rivastigmine patches, and 33 lost at least three points by roughly 24 weeks. The Irish cohort had a shorter follow-up, mixed dementia diagnoses and a different treatment setting. One participant aged 93 exceeded the Korean training range of 53–89. The Irish baseline function range of 18–70 was within the development range of 6–76. The Irish study's published averages were known before the freeze. We committed individual forecasts before opening participant-level follow-up or therapist ratings. [Training study](https://doi.org/10.1371/journal.pone.0182123) · [Protocol commit](https://github.com/difflabai/alz-perturb-gan/commit/3e11c37de84f10756f56ec96170e3a60a4e088b6) · [Prediction commit](https://github.com/difflabai/alz-perturb-gan/commit/3d2475bfd99960040f8914c468223ab606a7cea2)

| Four interviews among all 16 | Documented losses reached | Selected with unknown outcome | Brier error on 12 assessed ↓ |
| --- | ---: | ---: | ---: |
| ParticleGAN plus observed density | 1 | 0 | 0.229 |
| Observed density alone | 1 | 0 | 0.206 |
| Logistic regression | 0 | 1 | 0.207 |
| Korean event rate and random offers | 0.75 expected | 1 expected | 0.188 |
| Lower baseline daily function | 1 | 2 | — |
| Lower baseline cognitive screen (MoCA) | 2 | 1 | — |

Four outcomes were missing. Under every possible assignment to those people, the MoCA rule reaches one or two more losses than ParticleGAN. Neither rule has enough external evidence for clinical use. ParticleGAN forecast 27.8% mean risk in the 12 assessed, with 25% observed. Its Brier error exceeded the constant forecast by 0.041 (paired participant-bootstrap 95% interval −0.033 to +0.145). Across 750, 1,500 and 3,000 training updates it found zero, zero and one documented loss. Fresh draws reached one. Both formulation variants gave identical scores at the stored precision. It reached one of five documented declines of any size and missed the single loss of at least five points. The prespecified advancement criteria were missed. [All selections and missing-outcome bounds](interviews.csv) · [Calibration](calibration.csv) · [Paired error](paired_error.csv)

In the separate 62-person Korean reference group, ParticleGAN reached seven of 21 losses with 15 interviews, compared with eight for logistic regression. Korean outcomes were known from a previous study and could include carried-forward values. In Ireland the workbook labels five people as having Alzheimer’s disease and six as unspecified, whereas the article reports six and five. Of the four assessed with the workbook Alzheimer label, three lost at least three points. Ranking within the original 16 reached one of those three with ParticleGAN and two with MoCA. This small subset cannot support diagnosis-specific deployment. [Reference and subgroup results](interviews.csv) · [Irish study](https://doi.org/10.12688/hrbopenres.14464.2)

## What changed in everyday life?

Thirteen participants were assigned by site to seven weekly two-hour group sessions and three to usual care. Eleven and one, respectively, had daily-function follow-up. Among the 11 program participants assessed, four gained daily function, two stayed level and five lost function. Their mean change was +0.18 ADCS-ADL points (paired 95% interval −3.21 to +3.58), with individual changes from −8 to +12. The sole assessed usual-care participant gained six points. Site allocation and missing follow-up prevent a credible estimate of the program's effect. The study reported one choking episode during food practice that required immediate assistance. [Paired changes by arm and outcome](paired_changes.csv) · [Study and safety report](https://doi.org/10.12688/hrbopenres.14464.2)

![Paired changes in home function and caregiver distress for the 11 program participants with both measures](changes.png)

- **Classroom tasks.** Ten program participants had both home follow-up and at least one therapist rating in each of sessions 1–2 and 6–7. Of six whose task behavior rating rose, four gained daily function, one stayed level and one lost a point. Requiring all four session ratings left six participants, four with better task ratings and three of those with better home function. The workbook's task and general scores sum to the recorded total in all 69 observations. General scores reach 94, above what the article's five ten-point general items would imply. The comparisons use changes in recorded ratings, with no clinical cutoff. [Session coverage](attendance.csv) · [Paired comparisons](cross_domain.csv)
- **Memory and caregiver experience.** Of three participants whose delayed-memory scores rose, one gained daily function, one stayed level and one lost eight points. Caregiver distress fell for eight of 11, including four whose daily function declined. Mean distress fell 2.82 points (95% interval 0.12–5.52). The eight improvements warrant measuring distress as an outcome in its own right. [Cross-domain counts](cross_domain.csv) · [Participant and caregiver quality of life, communication and cognition](paired_changes.csv)

## Which rehabilitation outcome has randomized support?

In GREAT, 475 people were randomized to individualized, goal-oriented cognitive rehabilitation plus usual care or usual care alone. Participant ratings of their chosen everyday goals favored rehabilitation by 1.58 points at three months (95% CI 1.27–1.90) and 1.71 at nine months (1.35–2.08). In the separate 365-person PrAISED trial of exercise and functional activity for early dementia or mild cognitive impairment, the 12-month difference on the broader disability scale was −1.3 points (−5.2 to +2.6). For a study seeking to improve a chosen activity, measure that specific goal. A claim to preserve wider independence needs a broader functional endpoint and a randomized comparison. [GREAT trial](https://doi.org/10.1002/gps.5076) · [PrAISED trial](https://doi.org/10.1136/bmj-2023-074787)

## Reproduce

From the repository root, the fit command refits and verifies all archived arrays. The forecast restores generators, verifies the published wheel and evaluates the age and baseline-function coordinates of the class distributions. Irish MoCA and Korean MMSE are used only for within-cohort baseline rankings. The evaluation commands compare their outputs with the committed tables. [ALZ formulation](../replication_priorities/inputs/formulation.json) · [Current release at freeze](https://pypi.org/project/particlegan/0.16.2/)

```sh
python -m pip install -r research/rivastigmine_review/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B research/rivastigmine_review/fit.py /tmp/daily-task/korea --jobs 4
python -B research/daily_task_transfer/forecast.py /tmp/daily-task
python -B research/daily_task_transfer/evaluate.py /tmp/daily-task
python -B research/daily_task_transfer/practice.py /tmp/daily-task
python -B research/daily_task_transfer/figure.py /tmp/daily-task /tmp/daily-task/changes.png
```
