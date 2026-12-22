# How we counted improvement and tested the predictions

[Patient results](RESPONDERS.md) · [Study plan and first screen](https://github.com/difflabai/alz-perturb-gan/commit/e246faed8da3ef3f14d80482159553b662d9f971) · [Arm and visit choices](https://github.com/difflabai/alz-perturb-gan/commit/4c111c148ca8e97008350a38c8ace448b6320361) · [Training inputs](https://github.com/difflabai/alz-perturb-gan/commit/653ad5803b29d51a7c103c41b07db2536f6c062e)

## Which trials count?

We screened 1,470 interventional studies with posted results in the [21 December 2026 ClinicalTrials.gov snapshot](responders/screen.json). The [search by headings](responder_screen.py) led to [132 records](responders/screen.csv). [Our decisions](responders/review.csv) left 7 usable trials. This search can miss studies using other wording or reporting results only in articles. We had seen related results and trial summaries before drawing up the plan. The test is retrospective.

Use the seven global ratings to reconstruct an average grade. Score the best category +3, no change 0 and the worst −3. Subtract the control mean from the treated mean. Predict the difference between groups in the percentage rated at least slightly better. The input and target both come from the same counts. This is a data reconstruction exercise. It cannot independently test the clinical value of these ratings or identify an individual responder.

Each [pair](responders/pairs.csv) compares two arms of the same trial at one time. We give positive values to advantages for the first arm. Check [the two analysis populations](responders/readings.csv). Equal numbers do not guarantee the same people contributed. Adjusted arm means need not be simple averages of the responses. Studies use different rules for missing visits, different background treatments and different eligibility criteria.

The [seven ratings](responders/categories.csv) show any improvement, at least moderate improvement, no decline and a comparison of all possible cross-group pairs with half credit for a tie. A value of 50% on that last comparison indicates no tendency toward higher or lower ratings. None of the seven secondary dose or reference comparisons enter fitting. For the two pooled placebo arms of the immunoglobulin trial we add the original flow counts. The supplementary bounds assign everyone outside the rating set the best or worst binary outcome in opposite directions. They cover only the omitted people, leaving carried-forward values intact. They are not uncertainty intervals.

## What is directly observed?

* For [actual counts](responders/counts.csv), we use unadjusted differences per 100 and descriptive 95% Newcombe intervals with Wilson limits. Rounded rates stay rounded. We use the trial’s own adjusted analysis when interpreting efficacy. The descriptive intervals do not adjust for selection or multiple comparisons. The prediction table keeps one comparison per trial.
* [Other outcomes](responders/outcomes.csv) keep the original scales, sign and reported precision. Outcome and row numbers start at one. Group indices in the review start at zero. [People who did not finish](responders/flow.csv) and [people with a serious event](responders/events.csv) are distinct measures. The [comparison file](responders/comparison.csv) records the group mapping and uses the original denominators for each. A serious event during follow-up can be unrelated to the medicine. The totals cannot identify people who both benefited and had an event.
* **How much can the mean tell us by itself?** For a seven-category scale with mean m, at least max(0, m / 3) and at most min(1, (m + 3) / 4) of ratings can be positive. Extremes come from assigning scores of 0 or −3 to people without improvement and +3 or +1 to people with improvement. The normal approximation uses a cutoff of +0.5 and standard deviations 0.1 through 3.0 by 0.1. The maximum entropy control uses probabilities proportional to exp(b × score), choosing b to reproduce each arm mean. The [limits](responder_models.py) show how little one or two numbers may determine. They ignore finite denominators, rounding, different analysis sets and adjustment. For a difference we subtract the opposite limits. Treat them as examples under shared populations and simple means.

## What did ParticleGAN see?

1. We held out one of 7 groups at a time, including every other contrast connected by a tested ingredient. Shared background drugs given equally to both arms do not connect trials. We gave each training group equal weight and each trial in it an equal share. All preprocessing used training data only. Changing the direction of comparison reverses the sign, so training includes both directions at half weight. These are still the same trials.
2. [ParticleGAN 0.19.1](RELEASE.md) learned pairs of differences, one in mean change and one in the fraction responding. The [same formulation as in the Alzheimer’s project](../formulation.active.json) uses unified_v17 with 64 particles and batches of 64. The training prior noise is 0.15 and draw noise is 0.25. We used the published wheel without local edits. [Settings and sampling](linked_fit.py). There are 42 fits across two seeds (22, 251) and three runs per seed in each split. The main run adds independent training noise with standard deviation 0.1 after standardization and rescales the result. A second uses unaltered pairs. A third breaks the association by resampling the second coordinate independently before adding noise. [All fits](responders/runs.csv) record each generator and learned prior together, dispersion, correlation and a digest of 4,096 draws after 750, 1,500 and 3,000 updates.
3. For the [main forecast](responder_fit.py), the only numeric input at test time is the held difference in mean change. Each draw contributes in proportion to exp(−2 × squared distance) on that standardized first coordinate. We predict in both directions, subtract the reversed prediction, divide by two and average the two seeds at 3,000 steps. The same sign convention applies to controls. A synthetic draw counts as **zero** new trials.
4. Controls include zero difference, a line through zero, nearby observations with the same weighting, a line through generated pairs, and a normal approximation plus a maximum entropy model. The distribution models have the additional information of both means. In every split the normal model chooses a common spread to minimize weighted absolute error in the training arms, with ties going to smaller spreads. All forecasts are limited to ±100. We never supply held-out proportions to the predictor.
5. [Errors](responders/errors.csv) average absolute misses within each held group, then over groups. Units are people per 100. Counts for direction, false alarms and misses are per trial. Five more people improving per 100 illustrates a decision. It has no special clinical status. We show tests inside and outside the training range. The signed error column is prediction minus observation. [Group resampling](responder_eval.py) draws 10,000 times with replacement and compares the primary fit with each control. Negative differences favor ParticleGAN. This is a rough stability check with fitted predictions fixed. Training sets overlap. It ignores within-trial uncertainty.
6. We require 10% less error than the best comparator, an interval entirely below zero for the difference, lower error at both seeds and after every [group omission](responders/omission.csv), better performance than broken pairs, and at least five groups. Predicting a missing response would still need independent validation. See the [trial predictions](responders/graded.csv) and [decision by subset](responders/evaluation.json). Only the full model comparison is the primary forecasting check.

## Does splitting the two groups help?

The first test gave the normal model and the maximum entropy model both group averages. In a [follow-up planned after early results](https://github.com/difflabai/alz-perturb-gan/commit/921ca76554fc368ed55912cd22c53f3dd778b1af), we gave [ParticleGAN](responder_arms.py) the same two inputs. We retrained on each group average paired with its own response rate, giving each side half a trial’s weight. We predict each percentage separately, limit it to 0–100 and subtract. Switching groups reverses the sign. The test contains the same trials.

The [follow-up comparison](RESPONDERS_ARMS_PLAN.md) adds three alternatives that use both averages directly. We fit a straight line, an increasing curve that can have flat sections, and a weighted average of nearby measured groups. The curve interpolates linearly with constant tails. We also compare to the earlier ParticleGAN forecast. We score the two percentages separately to see when their errors cancel. See [the follow-up scores](responders/arms/evaluation.json).

## Reading the score tables

A false alarm means a predicted advantage of at least five per 100 when the observed advantage was below five. A miss is the opposite. Direction in **errors.csv** scores each forecast against the observed sign. The direction field in **evaluation.json** counts agreement between the input difference and the observed sign. Ties receive no credit. A comparison using both averages can be listed alongside a model using the difference.

Inside the training range means the absolute difference does not exceed the largest in training, including reversed pairs. Inside the absolute range also excludes differences smaller in magnitude than the smallest training example. With the two averages, both must be within the training bounds. Sizes refer to the analysis sets. The subsets reuse the fitted predictions. The best comparison in each subset is selected there and can change from row to row. None of these small sensitivity checks replaces the full comparison.

<!-- begin score tables -->

## Seven overall ratings

### ParticleGAN given the difference alone

The strongest comparison is **Line through zero**. The model’s average error minus this comparison is **0.21** per 100. The middle 95% of group resamples run from −0.28 to 0.77. ParticleGAN had a smaller average miss in 3 of 7 groups. **Did not pass the decision rule.**

| Method | Average miss | Right direction | False alarms at five | Misses at five |
| --- | ---: | ---: | ---: | ---: |
| ParticleGAN | 2.91 | 7/7 | 1 | 3 |
| ParticleGAN with broken pairs | 5.32 | 1/7 | 0 | 3 |
| ParticleGAN without added noise | 2.78 | 6/7 | 0 | 3 |
| Line through generated pairs | 2.74 | 7/7 | 1 | 1 |
| Line through zero | 2.70 | 7/7 | 1 | 1 |
| Nearby trial differences | 2.88 | 7/7 | 1 | 3 |
| Normal distribution | 2.80 | 7/7 | 1 | 2 |
| Maximum entropy | 3.44 | 7/7 | 0 | 3 |
| Predict no difference | 5.23 | 0/7 | 0 | 3 |

After 750, 1,500 and 3,000 updates the average misses were 2.92, 2.94, 2.91 per 100, respectively. At 3,000 updates the two seeds alone scored 2.90 and 2.91. See [all methods](responders/errors.csv), [trial forecasts](responders/graded.csv), [groups](responders/by_group.csv) and [omissions](responders/omission.csv).

Across the 14 final fits, the median standard deviation of the generated response was 0.97 on a scale with training standard deviation 1. Median correlation was 0.70 in generated pairs and 0.70 in training pairs. [Fit diagnostics](responders/runs.csv)

| Subset | Trials | Groups | ParticleGAN | Best comparison in subset | Its error |
| --- | ---: | ---: | ---: | --- | ---: |
| At least 20 per arm | 5 | 5 | 1.99 | Line through zero | 1.65 |
| Matching sample sizes | 7 | 7 | 2.91 | Line through zero | 2.70 |
| Inside absolute range | 5 | 5 | 3.45 | Line through zero | 3.34 |
| Outside training range | 1 | 1 | 1.79 | Line through zero | 0.31 |
| Inside training range | 6 | 6 | 3.10 | Nearby trial differences | 3.07 |
| Without mixed dementia | 6 | 6 | 3.28 | Line through zero | 3.07 |

### ParticleGAN given both group averages

The strongest comparison is **Line through zero**. The model’s average error minus this comparison is **1.39** per 100. The middle 95% of group resamples run from 0.34 to 2.57. ParticleGAN had a smaller average miss in 1 of 7 groups. **Did not pass the decision rule.**

| Method | Average miss | Right direction | False alarms at five | Misses at five |
| --- | ---: | ---: | ---: | ---: |
| ParticleGAN | 4.10 | 7/7 | 1 | 2 |
| ParticleGAN with broken pairs | 5.14 | 5/7 | 0 | 3 |
| ParticleGAN without added noise | 4.08 | 5/7 | 0 | 2 |
| Line through generated pairs | 2.74 | 6/7 | 0 | 1 |
| Nearby measured arms | 4.04 | 7/7 | 1 | 2 |
| Line through measured arms | 2.76 | 6/7 | 0 | 2 |
| Increasing curve through measured arms | 4.01 | 5/7 | 2 | 2 |
| Line through zero | 2.70 | 7/7 | 1 | 1 |
| Nearby trial differences | 2.88 | 7/7 | 1 | 3 |
| Normal distribution | 2.80 | 7/7 | 1 | 2 |
| Maximum entropy | 3.44 | 7/7 | 0 | 3 |
| Predict no difference | 5.23 | 0/7 | 0 | 3 |

After 750, 1,500 and 3,000 updates the average misses were 4.06, 4.04, 4.10 per 100, respectively. At 3,000 updates the two seeds alone scored 4.16 and 4.04. See [all methods](responders/arms/errors.csv), [trial forecasts](responders/arms/graded.csv), [groups](responders/arms/by_group.csv) and [omissions](responders/arms/omission.csv).

Across the 14 final fits, the median standard deviation of the generated response was 0.98 on a scale with training standard deviation 1. Median correlation was 0.95 in generated pairs and 0.96 in training pairs. [Fit diagnostics](responders/arms/runs.csv)

The [individual arm estimates](responders/arms/arms.csv) missed by 8.88 people per 100 on average. In 5 of 7 trials the subtraction missed by less than either arm alone, an indication of how often the two errors canceled in part.

| Subset | Trials | Groups | ParticleGAN | Best comparison in subset | Its error |
| --- | ---: | ---: | ---: | --- | ---: |
| Outside training range | 2 | 2 | 3.51 | Nearby trial differences | 0.87 |
| Inside training range | 5 | 5 | 4.33 | Line through generated pairs | 3.09 |

<!-- end score tables -->

## What happens with a different definition of improvement?

[Exploratory plan](https://github.com/difflabai/alz-perturb-gan/commit/e8965835527f22ca489568b6ba216bada69b4aef) · [Source and file hashes](responders/thresholds.json) · [Code](responder_thresholds.py) · [Results](responders/thresholds.csv)

The larger study’s five displayed pairs of bars show two grades of improvement, no change and two grades of decline. We verify the image, axis scale, baseline and color order, and measure bar heights. For each proportion, put the bars with favorable results one unit higher and the others one lower, then reverse. Use opposite errors across arms. The comparison is conditional on the displayed grades. The earlier seven-category trial remains the only GV-971 trial in prediction. This later analysis does not enter training or scoring.

## Can a combination of drugs leak into training?

A regression test exposed a potential error when a single combination joins two existing sets of drugs. The earlier version could lose a name in the combined label. [The corrected grouping](responder_data.py) collects all connected ingredients before updating any label. We tested indirect connections, changed the order of trials, and deliberately inserted overlap to check rejection. All actual groups and patient tables stayed identical. We repeated all 42 original fits after the change. The forecasts, baseline tables and run diagnostics matched byte for byte. This includes the digests of model parameters and draws at all three checkpoints. The additional 42 fits using both averages are a separate experiment. See [the regression tests](test_responders.py).

## Replay

Run from this directory in Python 3.11 with the [active dependencies](../requirements.txt) and [release setup](RELEASE.md). No network requests or training are needed to check the committed results.

```bash
export PYTHONPATH=..:../trial_effects
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B responder_screen.py --check
python -B responder_data.py --check
python -B responder_check.py --check
python -B responder_fit.py --check
python -B responder_eval.py --check
python -B responder_arms.py --check
python -B responder_arm_eval.py --check
python -B responder_thresholds.py --check
python -B responder_tables.py --check
python -B -m unittest test_responders test_responder_arms
```

To repeat training, set `WHEEL` to the [0.19.1 wheel](https://pypi.org/project/particlegan/0.19.1/) and `MODELS` to a new scratch directory. Use the same environment for exact replay. The code verifies the installed release against the wheel and reloads every saved generator and prior before comparing the generated values.

```bash
python -B responder_fit.py "$MODELS" --wheel "$WHEEL" --index $(seq 0 41)
python -B responder_fit.py "$MODELS" --check
python -B responder_arms.py "$MODELS-arms" --wheel "$WHEEL" --index $(seq 0 41)
python -B responder_arms.py "$MODELS-arms" --check
```

For independent source checks, `DATA` is the archived API directory containing query.json, headings.json and the [listed files](responders/records.csv) under outcomes. The large source files remain outside the repository. `responder_screen.py "$DATA" --refresh` and `responder_fetch.py "$DATA" --download` can retrieve a matching snapshot from the [registry](https://clinicaltrials.gov/data-api/about-api) while that release is current. A later version needs a new screen. Set THRESHOLD_FILE to the original JPEG named in [the source manifest](responders/thresholds.json).

```bash
python -B responder_screen.py "$DATA" --check
python -B responder_fetch.py "$DATA" --check
python -B responder_data.py "$DATA" --check
python -B responder_people.py "$DATA" --check
python -B responder_check.py "$DATA" --check
python -B responder_thresholds.py "$THRESHOLD_FILE" --check
```
