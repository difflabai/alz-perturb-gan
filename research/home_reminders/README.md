# Which memory aid should someone try, and when should we check back?

**Check whether the person can use the aid to carry out an actual task during the first week.** Of 11 held participants who completed half or fewer of their first-week calls and photos, ten later completed less than half. Among the 12 who initially did better, four also fell below half later. An early check can flag a problem, but the trial did not test whether an extra call fixes it. The model did not establish who should start with timed alerts instead of a coached voice recorder. [Randomized trial](https://doi.org/10.1111/jgs.17551) · [Released participant data](https://osf.io/v459f/) · [Week-one observations](early_performance.csv)

![Weekly task completion with reminders or a voice recorder and later outcomes for each held person with observations.](memory_tasks.png)

## What changed with each aid?

The Baylor trial randomly assigned 52 older adults with mild cognitive impairment or mild dementia to one of two ways of remembering future intentions. One group learned to set reminders. The other recorded a spoken plan linking a cue to the intended action. Everyone received phone training. The scored tasks involved making a call on the assigned day and taking a photo at the assigned location. These measures tell us whether someone acted on an intention. Alzheimer's pathology, prevention of decline and safe independent medication use were not established. [Trial methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC8821124/)

| Outcome | Timed reminders | Coached recorder | Difference, reminders minus recorder (95% CI) |
| --- | ---: | ---: | ---: |
| Week 1 tasks completed | 79.0% (25) | 65.4% (26) | +13.6 percentage points (−3.4 to +30.6) |
| Weeks 2–4, person-weighted average | 41.7% (24) | 46.7% (25) | −5.0 points (−21.8 to +11.8) |
| Week 4 tasks completed | 35.9% (23) | 48.0% (25) | −12.1 points (−30.4 to +6.2) |
| Change in care-partner-rated instrumental daily function | −0.05 (22) | −0.13 (24) | +0.08 scale points (−0.50 to +0.66) |
| Recorded initial phone-training time | 95.4 min (22) | 72.5 min (22) | +23.0 min (+5.5 to +40.4) |

Among participants with both measurements, the week-one to week-four change was −43.5 percentage points with reminders versus −16.0 with the recorder (difference −27.5, 95% CI −42.7 to −12.2). The specific tasks and locations changed over time. These totals do not identify why performance changed. Twenty-three of 26 reminder participants and 25 of 26 recorder participants were retained. The main endpoint uses at least two later weeks, including available observations from one eventual withdrawal. Requiring all three weeks gave 43.5% versus 46.7%. Both groups received an intervention, so these contrasts address the choice between aids. [All measured contrasts and denominators](trial_outcomes.csv) · [Individual observations](participant_outcomes.csv)

## What did the frozen treatment choices add?

At enrollment we used previous smartphone experience and baseline daily function. We set a margin of 15 percentage points of extra later task completion for choosing reminders. We fit the joint distribution of those two measures, first-week completion and later performance separately in each arm. The 12 reserved people per arm were excluded from every fit. Thirteen per arm had complete training inputs and the later target. We committed the predictions and all review priorities before opening any reserved later performance. The published time-by-treatment pattern was known at design. [Protocol](PROTOCOL.md) · [Frozen predictions and eight new fits](https://github.com/difflabai/alz-perturb-gan/commit/8b03b184139b70d5b9c9cec2a41d60a5c18b875d)

| Method | Enrollment error for later completion, 23 observed | Reminders selected, 24 candidates | Error after observing week one, 23 people | Later low completers found in seven review slots |
| --- | ---: | ---: | ---: | ---: |
| Arm-specific training average | 31.5 points | 0 | 31.5 points | 3.5 |
| Ridge regression | 31.9 | 0 | 20.6 | 7 |
| Five nearest training participants | 32.4 | 0 | 27.3 | 7 |
| ParticleGAN at 3,000 updates | 32.6 | 2 | 23.5 | 6 |
| Direct first-week completion | — | — | 28.6 | 6.67 |

The two people selected by ParticleGAN both happened to receive reminders. One completed none of the later tasks scored and the other averaged 91.7%. We have no recorder observation for either person. The raw inverse-randomization estimate was +7.6 percentage points per eligible participant (bootstrap interval 0 to +22.9). A separate bound shows exactly how little we can conclude about these 24 people: changing only those two assignments from recorder to reminders could change the cohort average by **−4.5 to +3.8 points**, allowing every possible unobserved recorder outcome. The raw estimate uses random assignment to estimate a population quantity and is particularly unstable when neither selected person received the comparator. The model missed the five-point error improvement required for advancement. [Both potential-outcome predictions](app_choices.csv) · [Threshold sensitivities and bounds](policy.csv) · [Forecast errors](errors.csv)

All eight fits used ParticleGAN 0.16.2 with the shared ALZ Unified v17 specification. The two settings gave identical arrays at the same seed. Enrollment errors were 32.0, 32.4 and 32.6 percentage points at 750, 1,500 and 3,000 updates. The corresponding week-one review yields were five, seven and six. Fresh final draws repeated the two enrollment choices and found six later low completers. The 1,500-step result was read after outcome scoring. [Shared formulation](../replication_priorities/inputs/formulation.json) · [Range of observed and generated inputs](support.csv) · [All review results](review_yields.csv)

## How should seven review appointments be used?

Twenty-three held people had a first-week task score and a later endpoint. Fourteen later completed less than half. With seven review places, regression and nearest neighbors each found seven, the direct first-week score found 6.67 in expectation after sharing ties, and ParticleGAN found six. One additional held participant had no first-week score or later task data. That person's need for direct contact cannot be inferred from an absent score. Among all 52, five of the 22 with perfect week-one scores and known later outcomes still fell below half. [Frozen priorities](review_slots.csv) · [Observed follow-up](early_performance.csv)

A post-hoc sensitivity analysis repeated the same 12-per-arm holdout 500 times on these same people, with equal capacity for each rule within each split. The direct early score averaged 6.30 known low completers found, ridge 5.97, and nearest neighbors 5.45, across 7.53 available slots on average. Ridge estimated the numerical completion rate more accurately, but the observed week-one score better prioritized review on average. Those repeated splits reuse participants. A new program would need to test whether a check-in actually improves the person's chosen task. [Resampling results and missingness](repeated_splits.csv)

## Does prompting help with tasks people actually choose?

In a separate counterbalanced home crossover, ten participant–care-partner pairs selected two daily tasks for two weeks with personalized prompts and two weeks of usual routines. Seven participants had MCI, two had dementia and one had subjective cognitive decline. Mean care-partner ratings of task completion increased from **2.67 to 2.91 out of 3**, and mean assistance burden fell from **0.18 to 0.09 out of 4**. The participant diary during control and photo log during prompting gave 24.4 and 26.5 completions out of 28 (published paired p=0.339). Different recording methods and unblinded care partners limit the comparison. This supports trying a reminder for a specific recurring task and checking whether it helps the person complete it with less assistance. [Home trial, Tables 3 and 7](https://pmc.ncbi.nlm.nih.gov/articles/PMC12353096/) · [Extracted home outcomes](home_crossover.csv)

In the earlier ten-person crossover laboratory test, seven completed a larger fraction of their scheduled water tasks with a prompt, three tied and none did worse. Mean accomplishment was 92.5% with prompts versus 55.8% with written cues and a clock. Nine of ten checked the clock or list less often. This was a short, supervised task. Neither crossover tested Baylor's two-app selection rule or the effect of extra follow-up calls. [Paired laboratory observations](laboratory_pairs.csv) · [Original laboratory study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7854961/)

For a broader independence outcome, DESCANT randomized 468 people with mild-to-moderate dementia to practitioner-guided memory aids or usual care plus a dementia guide. At six months the adjusted difference on the 0–60 Bristol Activities of Daily Living Scale was +0.38 points (95% CI −0.89 to +1.65, higher means greater dependence). A particular task may become easier even though durable, general independence remains unproven. [DESCANT randomized trial](https://pubmed.ncbi.nlm.nih.gov/34667103/)

## Reproduce

From the repository root with Python 3.11, the commands below download the Baylor SAV file and both primary-source XML tables, verify hashes, compare fresh fits with the archived arrays, restore the generators, and reproduce forecasts, scores and the plot. Subject labels were reassigned for the analysis. Each person contributes once to the primary decision evaluation.

```sh
python -m pip install -r research/home_reminders/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B research/home_reminders/fit.py /tmp/home-reminders --jobs 4
python -B research/home_reminders/predict.py /tmp/home-reminders
python -B research/home_reminders/score.py /tmp/home-reminders
python -B research/home_reminders/sensitivity.py /tmp/home-reminders
python -B research/home_reminders/home_studies.py /tmp/home-reminders
python -B research/home_reminders/figure.py /tmp/memory-tasks.png
```
