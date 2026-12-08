# Cognitive follow-up after six weeks of group PARO sessions

A six-week cognitive score missed more than half of the later gains in older day-center participants who interacted with a robotic seal. Of 58 PARO participants, 19 scored at least two Mini-Mental State Examination (MMSE) points above baseline a month after sessions ended. Ten of those 19 first crossed that threshold at the later visit. Among the 15 early gainers, nine retained their gain and five returned to or below baseline. An early score gives an incomplete basis for evaluating this activity. The data do not show what would have happened had sessions continued. [Individual score changes summarized by setting](gain_retention.csv) · [Trial](https://pubmed.ncbi.nlm.nih.gov/39182512/)

## Which people would limited follow-up reach?

We trained ParticleGAN on 35 PARO participants using baseline and week-6 MMSE, change in loneliness over those six weeks, and week-10 MMSE. A second set of models learned from 41 participants receiving usual activities. We reserved every participant in two other workbook settings and pushed individual forecasts before reading their week-10 outcomes. A decrease of at least two MMSE points since week 6 triggered review in this experiment. It is an operational threshold for a change in test performance. [Frozen protocol](PROTOCOL.md) · [Individual forecasts and appointment weights](forecasts.csv)

| Rule for the seven review appointments in the held PARO setting | Observed declines reached, out of five | Mean absolute week-10 MMSE error |
| --- | ---: | ---: |
| Random order, expected | 1.52 | — |
| Largest early MMSE gain | 0.50 | — |
| Carry the week-6 score forward, equal priority | 1.52 | 1.61 |
| Five nearest measured training participants | 1.67 | 4.26 |
| Logistic risk ranking and ridge score forecast | 2 | 3.38 |
| ParticleGAN, primary 3,000-update ensemble | 2 | 5.78 |

Of 23 held PARO participants, five declined and three of those five fell outside the model's seven slots. Against logistic regression, the difference was zero (paired 95% participant-bootstrap interval −2 to +2). The prespecified advancement criterion required at least two extra cases over each comparator with positive lower bounds. Fractional counts share tied places. After scoring, we checked wider budgets. The model reached four cases in ten appointments, but reaching the fifth required all 23. Regression reached all five in 19. These budgets describe this one held setting. [Measured yields and errors](held_results.csv) · [Paired uncertainty](paired_yields.csv) · [Workload](review_workload.csv)

The held usual-activities setting was quite different. Fifteen of 18 people declined, versus 15 of 41 in usual-activities development. The usual-activities model, five-neighbor rule and logistic regression each reached six cases in six slots. The model’s average predicted risk was 42%, compared with the observed 83%. The PARO-trained model transferred to that setting reached four in six slots. Source cohort and simple comparators materially changed the result. [Within-arm and cross-arm results](held_results.csv)

## What participants experienced

In Taiwan, the facilitated group activity replaced the center’s usual arts activity for 30 minutes weekly for six weeks. The authors report 120 randomized, 60 per arm. Two PARO participants left the day center. The workbook contains 58 PARO and 60 usual-activity participants with all three visits. Mean baseline MMSE was 20.22 and 21.17, respectively. Diagnosis was mild dementia; Alzheimer-specific pathology, independent daily functioning and participant-level adverse events were unavailable. [Authors’ open workbook](https://doi.org/10.17632/ffkkktjr2c.3) · [Trial registration and activities](https://clinicaltrials.gov/study/NCT05102201)

| Change from baseline | PARO at week 6 | Usual activities at week 6 | PARO at week 10 | Usual activities at week 10 |
| --- | ---: | ---: | ---: | ---: |
| MMSE, higher is better | +0.26 | +0.57 | +0.55 | −1.95 |
| Loneliness, lower is better | −5.36 | +9.18 | −1.52 | +1.23 |
| Depressive symptoms, lower is better | −2.64 | −1.52 | −3.31 | −2.40 |
| Well-being, higher is better | +9.72 | +0.18 | +5.14 | +2.58 |

The week-10 difference in mean MMSE change was +2.50 points. Fifteen of 58 PARO participants and 34 of 60 usual-activity participants scored at least two points below baseline. The proportions gaining at least two points were closer (19/58 and 16/60). Assigning the two missing PARO participants any change possible on the 0–30 scale gives a mean-change contrast of +1.48 to +3.48. These bounds cover missing scores only. The paper describes four centers, but the workbook has five setting codes. Four codes contain a single arm and the fifth contains 35 PARO participants and one control. This limits what the public records can establish about treatment differences within centers. One control's recorded age was 55 despite the minimum age of 65. A second had a week-6 well-being score of 118 on a 14–70 scale. Excluding the latter changes the usual-activity week-6 mean well-being change from +0.18 to −0.73. [Observed changes](trajectories.csv) · [Range and age checks](sensitivity.csv) · [Missing-outcome bounds](missing_bounds.csv)

![Change in cognitive score for each observed pair of week-6 and week-10 changes](early_and_late_gains.png)

The dashed lines mark a gain of two or more points at each visit. Dot area represents the number of people with the same pair of scores.

In an independent trial with 415 residents in 28 care facilities, PARO produced more observed engagement than an otherwise similar plush toy. The trial showed no additional advantage over the toy on mood or agitation. A New Zealand pilot recorded more smiling and talking to staff during PARO sessions and some participants declined or reacted negatively to the robot. A day center can evaluate participation, enjoyment and distress directly when offering the activity. Longer-term preservation of memory and everyday independence remains untested by these comparisons. [Randomized plush-toy comparison](https://pubmed.ncbi.nlm.nih.gov/28780395/) · [Community pilot](https://pubmed.ncbi.nlm.nih.gov/28668664/)

## Reproduce

All eight fits reproduced from scratch with the current PyPI release, ParticleGAN 0.16.2, and the ALZ Unified v17 formulation. The two variants generated identical arrays for matched arm and seed. Primary held-PARO mean absolute score errors at 750, 1,500 and 3,000 updates were 3.83, 4.15 and 5.78 points. Fresh draws from restored weights exchanged one of seven slots and still found two cases. [Formulation](../replication_priorities/inputs/formulation.json) · [Replay and fresh forecasts](fresh_inference.csv)

Run from this directory in the project Python environment. These commands check the workbook hash, model weights, predictions, empirical results and figure against the archive.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cache=/tmp/alz-paro-followup
python -B fit_paro.py "$cache" --jobs 8
python -B forecast_paro.py "$cache"
python -B score_paro.py "$cache"
python -B redraw.py "$cache"
python -B interpret.py "$cache"
```
