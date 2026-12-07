# More frequent use of everyday memory strategies

At six months, 11/21 assessed participants assigned to metacognitive training and 5/22 assigned to cognitive exercises reported a gain of at least 0.50 in how frequently they used simple memory strategies. The threshold is an analyst choice on a 0–4 scale. These strategies include external aids and organizing information. The deposited file omits five early withdrawals and two further participants lack the paired scores. Even if all missing outcomes favor the comparison arm, the difference in this trial remains +12 percentage points. [Original trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC11121656/) · [Source data](https://data.mendeley.com/datasets/s24bb5p42t/1)

In an exploratory check, 12/21 versus 6/22 gained at least 0.25 points and 6/21 versus 2/22 gained at least a full point. At the half-point threshold, the direct arm-rate forecast missed the held-out arm difference by 12.7 percentage points on average. The recall-based primary forecast missed by 29.9 points. The fitted relationship between visual recall and increased strategy use even changed sign across the two training folds.

## Randomized arm comparison

| Measure | Result |
| --- | --- |
| Participants meeting the goal, intervention / comparator | 11/21 and 5/22 |
| Observed intervention-minus-comparator difference | +29.7 percentage points |
| 95% Newcombe interval among individually known outcomes | +0.9 to +52.7 points |
| Difference allowing all feasible outcomes among the randomized allocations | +12.0 to +40.0 points |

The randomized bounds describe missing outcomes in this sample. The confidence interval describes sampling uncertainty among people with known outcomes. The source data and the separate randomized trials below were already public.

## Held-out forecasts

From the training participants, estimate how the second outcome varies with the original score. Apply this relationship to each arm’s score distribution. Held-out participants supply only their assignment for forecasting and their actual outcome for scoring. The direct baseline uses the goal outcomes observed in the training arm. Lower values are better for both metrics. The Brier score is the mean squared error of a forecast probability against the binary participant outcome. The arm-difference metric gives the two folds equal weight.

| Forecast | Participant Brier score | Mean error in the arm difference, percentage points |
| --- | ---: | ---: |
| ParticleGAN primary and the fitted score-to-goal relationship | 0.2619 | 29.92 |
| ParticleGAN challenger and the fitted relationship | 0.2619 | 29.93 |
| Observed score distributions and the same relationship | 0.2621 | 29.90 |
| Observed goal rate in each arm | 0.2480 | 12.73 |
| Arm rates halfway toward the pooled goal rate | 0.2505 | 15.00 |
| Pooled goal rate | 0.2647 | 30.00 |

The primary model predicted arm differences of -0.1 and +0.2 points. The held-out differences were +36.4 and +23.6. Direct arm rates had the smallest error on both metrics. The comparison provides no basis for prognostic use in individual patients. [Protocol](PROTOCOL.md) · [Fold predictions](results.json) · [Native outcome counts](native_counts.json)

## Independent randomized evidence

In a separate randomized study of 40 people with single-domain amnestic MCI and their study partners, both groups received the Memory Support System calendar. One group also received twelve one-hour training sessions over six weeks. Its improvement in partner-rated memory activities was greater at training end and eight weeks later. At six months the between-group change was uncertain. This directly supports a short-term compensatory strategy. Whether that improvement lasts, transfers to broader independence, or applies to the metacognitive program remains open. [Greenaway et al., Memory Support System trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC3766962/)

## Reproduce

Use the [parent study environment](../README.md#reproduce-the-comparison) to replay the eight ParticleGAN fits with the checked ALZ formulation. In this directory, run the following commands to download the pinned source, verify the original folds, rebuild the anonymous paired counts and reproduce the goal forecasts. Each command compares its output with the archive by default.

```sh
python -B pair_outcomes.py
python -B evaluate_goals.py
```
