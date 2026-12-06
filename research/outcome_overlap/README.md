# What does escalating donepezil from 10 to 23 mg change?

In a 24-week randomized trial of people with moderate to severe Alzheimer’s disease already taking 10 mg/day, escalation to 23 mg improved the average Severe Impairment Battery score by 2.2 points relative to continuing 10 mg. Daily function declined by 1.2 ADCS-ADL points in both arms. Withdrawal attributed to an adverse event occurred in 182/981 versus 39/486 randomized participants, an excess of 10.5 percentage points (95% CI 6.9 to 13.8), or about one additional withdrawal per ten escalations. The trial establishes a cognitive score difference and a tolerability cost. It gives no average functional advantage to support escalation for preserving independence. [Randomized trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC3068609/) · [Trial flow and results](https://clinicaltrials.gov/study/NCT00478205?tab=results)

Clinicians rated global change with caregiver input on the seven-level CIBIC+. With last observations carried forward, the FDA review reports 22.3% improved on 23 mg and 21.1% on 10 mg. The group mean comparison had p = 0.179. Only 682 and 395 participants had a recorded week-24 global score. We enumerated integer score distributions consistent with the observed-case mean and sample SD rounded to two decimal places, and with the reported carried-forward categories. The number with a documented week-24 improvement could range from 56 to 203 on 23 mg and 33 to 97 on 10 mg. Dividing by everyone randomized gives a difference between −14.3 and +13.9 percentage points. These are bounds from specified summaries, without a sampling adjustment. Actual week-24 rating counts by dose would resolve the uncertainty. [FDA statistical review, Table 6 and Figure 2](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2010/022568Orig1s000StatR.pdf#page=21)

For reproducibility we use the endpoint-specific FDA denominators of 908 and 459 for the carried-forward categories. At rounding tolerance ±0.05 percentage points, the three published 23 mg percentages cannot all arise from integer counts with this denominator. At ±0.10 they can. The reported bounds allow ±0.15, which admits five high-dose tables and one lower-dose table. The registry gives 685 and 399 trial completions. Without linking those completions to global ratings, 0–203 and 10–97 participants could have both completed and had a carried-forward global improvement. The observed-case calculation uses two additional moments. An early carried-forward rating alone cannot document improvement at week 24. [Source inputs](source_counts.csv) · [Calculated counts and uncertainty](treatment.json)

## Can the model recover the number with both favorable outcomes?

In the home-exercise study, 30 participants contributed documented ADCS-ADL maintenance at weeks 12 and 24. Each variant beat the three simple methods on both measures in half 1. The empirical training-arm association was better on both in half 0. One usual-care half had no documented week-24 maintenance, so its two margins alone fixed its joint count.

We gave each method the two documented outcome totals and size of the reserved arm. Missing measurements count as no documented success. Individual linkage was withheld for prediction and restored for scoring. Each arm’s model used 4,096 two-outcome draws per seed from the frozen 3,000-update ParticleGAN 0.16.2 fits with the Alzheimer’s Unified v17 settings. Generated counts were scaled to the real training arm size before smoothing. Published drug outcomes above were analyzed separately from this within-trial forecast. [Decision rule](PROTOCOL.md) · [Reference formulation](../patient_outcomes/formulation.json)

| Method | Log loss, half 0 | Log loss, half 1 | Absolute error, half 0 (pp) | Absolute error, half 1 (pp) |
| --- | ---: | ---: | ---: | ---: |
| Primary | 0.592 | 0.317 | 5.89 | 1.95 |
| Challenger | 0.592 | 0.317 | 5.89 | 1.95 |
| Empirical | 0.562 | 0.326 | 5.61 | 2.14 |
| Independence | 1.261 | 0.535 | 10.16 | 5.10 |
| Uniform | 0.896 | 0.693 | 9.38 | 3.57 |

Both measures favor smaller values. The log score evaluates the probability assigned to the observed joint count. Absolute error measures the difference between the expected and actual proportion of participants with both outcomes. Scores give each arm equal weight. Neither variant consistently improved on all simple references in both halves. Use direct linked outcomes or show feasible bounds when making a decision from separate totals. [Arm-level predictions and observations](scores.csv) · [Decision](decision.json)

## Reproduce

Run from the repository root using the environment documented for the arm-specific study. Each forecast reconstructs the four outcome combinations from its eight saved weights. The clinical calculation uses the public data extracts in this directory. [Environment and weight provenance](../arm_specific_response/README.md)

```sh
python -B research/verify_formulation.py --check-pypi
python -B research/outcome_overlap/estimate.py margins 0
python -B research/outcome_overlap/estimate.py margins 1
python -B research/outcome_overlap/estimate.py forecast 0
python -B research/outcome_overlap/estimate.py forecast 1
python -B research/outcome_overlap/score.py
python -B research/outcome_overlap/treatment.py
```
