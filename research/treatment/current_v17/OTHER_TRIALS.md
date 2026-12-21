# Did thinking scores tell us who would keep more everyday skills?

**We missed two possible warnings.** We predicted a small advantage for lanabecestat and for Octagam, an immune globulin product. In both studies the group taking the drug did worse on the daily activity measure. One trial stopped early. The other comparison had just 13 people. Neither result establishes harm.

**What this changes.** Keep measuring daily skills directly. A straight line based on the thinking scores got all six directions right, but it missed the size of the differences too. This test found no new treatment and gives us little reason to use a thinking test alone to prioritize a medicine.

![In three examples the model underestimated the size of the trial differences. For lanabecestat it also missed the direction. That trial stopped early.](../../../docs/other-trials.svg)

## What happened in the six comparisons?

We matched a thinking measure to daily activities in **6 of 14** additional trials. For each measure, we put the group difference on a scale of 100 by dividing by the published range. A positive number favors the first option. A point on this scale is a fraction of the questionnaire range. It does not mean a percentage of independence gained.

| Trial comparison | Weeks | Thinking | Forecast for daily skills | Reported daily skills |
| --- | ---: | ---: | ---: | ---: |
| [Rivastigmine, smaller vs larger patch](https://clinicaltrials.gov/study/NCT00506415?tab=results) | 48 | −1.14 | −0.30 | −3.21 |
| [Rivastigmine, patch vs capsules](https://clinicaltrials.gov/study/NCT01399125?tab=results) | 24 | −0.29 | −0.09 | −0.26 |
| [Aducanumab, lower dose vs placebo, ENGAGE](https://clinicaltrials.gov/study/NCT02477800?tab=results) | 78 | +0.68 | +0.21 | +1.32 |
| [Aducanumab, lower dose vs placebo, EMERGE](https://clinicaltrials.gov/study/NCT02484547?tab=results) | 78 | +0.82 | +0.24 | +1.51 |
| [Lanabecestat vs placebo](https://clinicaltrials.gov/study/NCT02783573?tab=results) | 78 | −2.95 | +0.13 | −5.02 |
| [Octagam vs placebo](https://clinicaltrials.gov/study/NCT00812565?tab=results) | 24 | −3.83 | +0.67 | −4.36 |

* **Rivastigmine** gives us the most useful direct comparison. In [OPTIMA](https://pubmed.ncbi.nlm.nih.gov/22796905/), people declining on the smaller patch were randomly assigned to continue it or switch to the larger patch. Everyday skills declined in both groups. Changes averaged −6.2 and −4.4 on a 56-point scale, respectively. The adjusted analysis favored the larger patch by 2.2 points (95% interval 0.8 to 3.6). The thinking comparison was inconclusive at 48 weeks. Serious events were reported in 44/283 and 44/280. Missing results were handled by carrying observations forward. This study tested slowing loss in a selected population. It did not show recovery. A separate comparison of the patch with capsules was inconclusive.
* **Aducanumab** had differences of less than one original daily activity point in each lower-dose comparison. Both intervals included zero. These results do not establish a benefit.
* **Lanabecestat** illustrates the danger of crediting a small model preference. [DAYBREAK-ALZ](https://pmc.ncbi.nlm.nih.gov/articles/PMC6902191/) stopped early for futility. At 78 weeks the reported model difference for 20 mg versus placebo was −2.95 on the original daily scale (95% interval −6.49 to +0.58). The analysis included 369 and 357 participants with data, far more than completed that visit. Serious events affected 50/588 vs 50/558. For **Octagam** only six vs seven people contributed to the selected 24-week comparison. We found no matching test of that difference.

[Original values, adjusted analyses and missing visits](comparators/results.csv) · [Severity and follow-up](comparators/population.csv) · [Safety](comparators/harms.csv)

## Why the model struggled

In the training trials the correlation between thinking and daily skills was only **0.092** under our weighting and reversal rule. The two ParticleGAN runs gave 0.059 and 0.080. The model reproduced that weak overall relationship. Its forecasts had just 11% of the variation in the six study estimates. Breaking the link between the two measures during training even reduced the average error slightly. This is poor evidence for use on a new drug.

Two doses or forms of rivastigmine count as one treatment group for scoring. The two aducanumab studies count as one more. That leaves only **four groups**, below the five required even to consider a winner. Questionnaire versions and follow-up also differ. We know the study reports and cannot claim a blinded test.

## Did ParticleGAN add value?

We held out the other trials and excluded the test drugs from the [first training set](LINKED.md). That left **37 trials of 29 medicines**. We counted both directions of each comparison so reversing the order should reverse the prediction. This adds no patients. Every training medicine had equal weight. We measured the absolute miss in daily activity points on a scale of 100, averaging within treatment groups before averaging across them. The test has **6 trials in 4 groups**.

| Approach | Average miss, lower is better |
| --- | ---: |
| Predict a tie | 3.132 |
| Average similar real comparisons | 3.176 |
| Straight line through real measurements | 2.936 |
| ParticleGAN v17 before smoothing | 3.244 |
| **ParticleGAN v17 with smoothing, main test** | **3.226** |
| v21 with smoothing | 3.212 |
| Straight line through smoothed v17 examples | 2.989 |
| Smoothed v17 with the measurements unpaired | 3.126 |

Our main model missed by 0.290 more than the straight line (95% interval −0.143 to +0.742). Its runs scored 3.253 and 3.199. Earlier checkpoints scored 3.270 and 3.168. A line fitted to generated examples trailed the real-data line by 0.053 (0.019 to 0.087).

The [plan](OTHER_TRIALS_PLAN.md) required at least 10% lower error than every comparison rule, a paired interval below zero against the strongest rule, both runs ahead and a loss of accuracy when the two measurements were unpaired. **The main forecast did not pass.** The intervals come from 10,000 resamples of treatment groups with forecasts fixed. They omit variation from retraining and uncertainty within each study. We compared the [two straight lines](other_trials/slopes.csv) in more detail after scoring. These are small retrospective checks on public studies we already knew. We used group measurements only. Our CellGemma results play no part in this test.

[Selection rules](OTHER_TRIALS_REVIEW.md) · [All inclusions and exclusions](other_trials/review.csv) · [Training drugs](other_trials/training.csv) · [Trial data](other_trials/pairs.csv) · [Predictions](other_trials/predictions.csv) · [Learning curves](other_trials/runs.csv) · [Errors](other_trials/errors.csv) · [Leaving each group out](other_trials/leave_one_out.csv)

## Reproduce this test

[Plan](https://github.com/difflabai/alz-perturb-gan/commit/d59ccc33b12c265c4389fac4dddc35360c71b74d) · [Inputs](https://github.com/difflabai/alz-perturb-gan/commit/422bb6cdecb24bd31062115eb3484a885777a606) · [Forecasts before grading](https://github.com/difflabai/alz-perturb-gan/commit/7dade122d097c85146918c2d1f5b92bc0a5b1686)

Use the [0.19.1 environment](RELEASE.md) and [Alzheimer’s settings](../formulation.active.json) in this directory. The main model uses unified_v17, adding independent variation of 0.10 training standard deviations on each axis. Each run uses 3,000 steps, with checks at 750, 1,500 and 3,000. Each checkpoint has 4,096 generated examples. The main forecast averages nearby examples using a width of half a training standard deviation, takes half the difference between forward and reverse directions and averages the two seeds. These commands check the saved results and independently repeat all 8 fits with the verified wheel in `W`.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B other_trials_fit.py --check
python -B other_trials_eval.py --check
python -B other_trials_lines.py --check
python -B -m unittest test_other_trials
cache=$(mktemp -d)
python -B other_trials_fit.py "$cache" --wheel "$W" --index $(seq 0 7)
python -B other_trials_fit.py "$cache" --check
```

For the source extraction, point `DATA` at the cache with the [original study records](comparators/reports.csv) in `outcomes/TRIAL.json` using each trial identifier. Run `python -B other_trials_data.py "$DATA" --check`.
