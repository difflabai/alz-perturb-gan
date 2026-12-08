# Can an early cognitive screen shorten follow-up in a THC–CBD trial?

**Keep the week-26 cognitive and caregiver assessments for everyone in a replication.** ParticleGAN flagged four of 25 evaluable participants at week 12 as having less than a 20% chance of maintaining both outcomes. Two of them maintained both, one in each trial arm. A fifth flagged person had missing follow-up. Among participants whose early MMSE stayed flat or fell, four of ten later maintained both outcomes. [Frozen protocol](PROTOCOL.md) · [All 28 forecasts and observed outcomes](participant_decisions.csv)

![Observed maintenance on MMSE and on both independent outcomes, with individual held-out forecasts](followup.png)

## What did the treatment groups experience?

Cury and colleagues randomized 29 people with Alzheimer-associated dementia. The study compared a specific oral extract containing 0.350 mg THC and 0.245 mg CBD daily with placebo for 26 weeks. One of 15 assigned to active treatment withdrew before dosing. The public clinical and event workbooks contain 14 people per group. At week 26, 13 active and 12 placebo participants had MMSE, ADAS-Cog and DSRS measurements. All comparisons below retain the workbook's recorded randomized group. [Primary study](https://doi.org/10.1177/13872877251389608) · [Public participant data](https://data.mendeley.com/datasets/j5xdt8fd3s/4)

| Week-26 measure | Mean change on extract | Mean change on placebo | Active minus placebo, adjusted (95% CI) |
| --- | ---: | ---: | ---: |
| MMSE cognitive screen, higher is better | +0.62 | −1.08 | +1.88 (−1.05 to +4.82) |
| ADAS-Cog cognition, lower is better | +3.23 | +3.17 | −0.17 (−11.52 to +11.19) |
| DSRS caregiver-rated dementia severity, lower is better | +0.31 | +0.75 | −1.51 (−7.03 to +4.02) |
| QoL-AD quality of life, higher is better | +0.31 | +1.08 | −0.52 (−2.14 to +1.11) |

The MMSE difference in mean change was +1.70 points, close to the authors' report. Nine of 13 assessed treated participants and four of 12 placebo participants matched or exceeded their baseline MMSE. The adjusted estimates above account for each scale's continuous baseline and age, with HC3 standard errors and a t interval. The original paper used repeated measurements and a different baseline adjustment. Dropping one participant at a time gave MMSE point estimates between +1.16 and +2.48. The data are consistent with a modest screen-score benefit and with no benefit. [Endpoint results](treatment_effects.csv) · [Leave-one-out results](leave_one_out.csv)

The two other scales were at or better than baseline in **4/13 on extract and 4/12 on placebo**. Five of the nine treated participants who maintained MMSE worsened on at least one of those measures. The between-arm difference in joint maintenance was −2.6 percentage points (95% Newcombe CI −35.6 to +30.6). Assigning all four missing randomized outcomes in the two opposing directions allows differences from −16.2 to +11.4 points in these 29 people. That range describes missingness. The wider confidence interval describes sampling uncertainty among evaluable participants. DSRS covers daily activities and cognition. A zero change on either scale is a descriptive threshold and does not measure how much improvement a person would notice. These observations leave preservation of everyday independence unresolved. [Observed counts](observed_risks.csv) · [Missing outcomes](missing_bounds.csv)

Drowsiness occurred in 8/14 on extract and 4/14 on placebo (difference +28.6 points, 95% CI −7.2 to +55.9). Confusion, loss of balance, dizziness or drowsiness was recorded in 9/14 and 10/14, respectively. The workbooks establish which events a person reported during the study. The small groups and lack of event timing limit attribution and estimates of tolerability. [Event counts and intervals](observed_risks.csv) · [Published safety table](https://sechat-images.s3.amazonaws.com/Cury_et_al_2025_c14d33f878.pdf#page=8)

## How well did the model predict later maintenance?

Each person's probability came from a fit excluding their entire record. Three participant folds, two settings and two seeds gave 12 fits of the shared ALZ Unified v17 formulation on PyPI ParticleGAN 0.16.2. Only 14, 17 and 17 complete people contributed to training across the respective folds. The model learned the joint distribution of week-12 MMSE change, week-26 ADAS-Cog change and week-26 DSRS change for each arm. We conditioned the week-26 forecast on the participant's early MMSE change by selecting the closest quarter of generated draws. For missing early MMSE we used all draws for the assigned arm. Each person contributes once to scoring. [Shared formulation](../replication_priorities/inputs/formulation.json) · [Fit](fit.py) · [Forecast](forecast.py)

| Forecast at 12 weeks | Mean squared probability error ↓ | Flagged among 25 evaluable | People wrongly flagged among eight who maintained both |
| --- | ---: | ---: | ---: |
| Primary ParticleGAN, 3,000 updates | 0.233 | 4 | 2 |
| Challenger ParticleGAN, 3,000 updates | 0.233 | 4 | 2 |
| Training frequency in the same arm | 0.240 | 0 | 0 |
| Nearest measured participants in the same arm | 0.333 | 3 | 1 |
| Observed week-12 ADAS-Cog and DSRS status | 0.284 | 15 | 3 |
| Additional check after scoring, training frequency pooled across arms | 0.223 | 0 | 0 |

The primary had lower average error than the three prespecified benchmarks. Its 16% flag rate missed the required 20%, and two later maintainers would have lost follow-up. One observed maintainer received a forecast of zero. At 750, 1,500 and 3,000 updates the model's error was 0.241, 0.236 and 0.233. Both settings gave identical states and draws at matched seed and fold. A simpler pooled-frequency check added after scoring had lower error still. This was internal cross-validation in a single small trial. No one was randomized to stop treatment or to abbreviated follow-up. [All checkpoints and benchmarks](model_scores.csv) · [Pooled check](pooled_baseline_sensitivity.csv) · [Early screen comparisons](concordance.csv)

## Source checks

The workbook codebook identifies group 1 as placebo and group 2 as treatment. Each of 28 IDs agrees with the separate event workbook. The coded age means and the six checked event counts match the direction in Tables 1 and 3. The published Table 1 places baseline MMSE, ADAS-Cog and DSRS in the opposite arms to Table 2 and the Results prose. The workbook supports the Table 2 ordering. Among people with a week-26 MMSE, baseline means were 16.08 placebo and 13.15 active. Across all 28 they were 16.43 and 13.79. The published MMSE interval in Table 2 includes zero alongside a p value of 0.004. The available records do not identify the model contrast behind that pairing. We used the documented arm codes throughout. [Baseline table](https://sechat-images.s3.amazonaws.com/Cury_et_al_2025_c14d33f878.pdf#page=5) · [Outcome table](https://sechat-images.s3.amazonaws.com/Cury_et_al_2025_c14d33f878.pdf#page=7)

We treated 999 as missing and used the Table 2 DSRS direction, where higher scores mean worse function. The protocol PDF bundled with the dataset describes that direction in reverse. A source zero for week-26 QoL-AD falls outside its 13–52 range. We excluded it from the secondary QoL calculation after inspecting the range. No forecast uses QoL. [Extraction and workbook hashes](sources.py) · [Data dictionary and study protocol](https://data.mendeley.com/datasets/j5xdt8fd3s/4)

## Reproduce

The derived tables use the public version 4 data by Laboratório de Cannabis Medicinal e Ciência Psicodélica LCP (2025), licensed under CC BY 4.0. The extraction selects clinical measures, links adverse events, replaces study IDs with shortened hashes and derives three participant folds. The model states, draws and predictions were committed before scoring. Use the ALZ CPU training environment plus pandas, openpyxl, SciPy, statsmodels and Matplotlib. Run from this directory. The default commands verify stored outputs and each refit compares state arrays and draws exactly. [Version 4 and license](https://data.mendeley.com/datasets/j5xdt8fd3s/4) · [Training dependencies](../replication_priorities/risk_readout/requirements.txt)

```bash
curl -fL https://data.mendeley.com/public-api/zip/j5xdt8fd3s/download/4 -o /tmp/cury-v4.zip
python -B sources.py /tmp/cury-v4.zip
for fold in 0 1 2; do
  for setting in primary challenger; do
    for seed in 22 251; do
      python -B fit.py "$fold" "$setting" "$seed"
    done
  done
done
python -B forecast.py
python -B score.py
python -B figure.py
```
