# Does adding high-dose vitamin E to memantine preserve everyday independence?

TEAM-AD randomized 613 people with mild-to-moderate Alzheimer’s disease who were taking a cholinesterase inhibitor. Most were male US veterans. The comparison here is memantine 20 mg/day with or without alpha-tocopherol 2,000 IU/day. Average follow-up was 2.27 years. The trial’s primary outcome was change in the Alzheimer’s Disease Cooperative Study Activities of Daily Living Inventory (ADCS-ADL), where a higher score indicates better function. [Primary report and safety table](https://pmc.ncbi.nlm.nih.gov/articles/PMC4109898/) · [Registry results](https://clinicaltrials.gov/study/NCT00235716?tab=results)

Vitamin E alone slowed the average decline relative to placebo by 3.15 points (95% CI 0.92 to 5.39, multiplicity-adjusted P = 0.03). For the combination versus memantine, the estimate was −0.22 points (−2.44 to +2.01, adjusted P = 0.85). The negative interaction between the assigned drugs had P = 0.03. The trial provides little support for adding vitamin E to memantine to preserve daily function. Serious infections or infestations occurred in 31 people on the combination, 23 on memantine and 11 on placebo. These descriptive counts and the number of safety comparisons limit attribution to the add-on. [Published treatment contrasts](published_adl.csv) · [Function by visit and longitudinal average](adl_contrasts.csv) · [TEAM-AD](https://pmc.ncbi.nlm.nih.gov/articles/PMC4109898/)

The modeled outcome is a documented increase of at least one level of dependence, a trial secondary outcome. The four arms had 79/140 (placebo), 87/142 (memantine), 80/140 (vitamin E) and 87/139 (both) among people with a follow-up assessment. The trial’s four-group log-rank P was 0.69. There were respectively 12, 13, 12 and 15 people with no follow-up assessment. Among assessed people the combination minus memantine difference was +1.3 percentage points (95% CI −9.9 to +12.5). Allowing every unassessed outcome to differ by assignment gives a range of −8.0 to +10.1 points among all assigned people. The model forecasts documented increases per randomized participant, including 87/154 on the combination. [Dependence analysis](dependence.csv) · [All contrasts](team/contrasts.csv) · [Registry definition](https://clinicaltrials.gov/study/NCT00235716?tab=results)

## Forecasting the combination arm

The previous four-arm study, DOMINO-AD, supplied one development case. We used its combination outcomes to choose a ParticleGAN weight for each empirical rule. We locked these weights before training on the new trial arms. Only placebo and the two single-treatment arms entered the new fits and forecasts. Within each source arm, two seeds and two settings used the ALZ Unified v17 formulation on ParticleGAN 0.16.2 for 3,000 updates and 4,096 draws per fit. All comparisons use randomized participants as the unit of evidence. [Frozen protocol](PROTOCOL.md) · [Development losses and weights](calibration.csv) · [ALZ formulation](../patient_outcomes/formulation.json)

The additive rule sums each drug’s change in outcome probabilities. The odds rule multiplies the category odds ratios. The calibrated rule mixes predictions from observed counts and ParticleGAN. The guarded rule gives the model zero weight if it misses a documented source category or predicts a source event rate outside the Wilson interval for the observed proportion. Lower absolute event-rate error and lower multinomial log loss are better. All loss intervals condition on the frozen forecasts.

### TEAM-AD

| Forecast | Model weight | Predicted event rate | Absolute error (percentage points) | Log loss |
| --- | ---: | ---: | ---: | ---: |
| Empirical, additive | 0 | 56.56% | 0.069 | 0.91690 |
| ParticleGAN, additive | 1 | 56.49% | 0.004 | 0.93465 |
| Calibrated, additive | 0 | 56.56% | 0.069 | 0.91690 |
| Guarded, additive | 0 | 56.56% | 0.069 | 0.91690 |
| Empirical, multiplicative odds | 0 | 56.54% | 0.049 | 0.91692 |
| ParticleGAN, multiplicative odds | 1 | 56.38% | 0.117 | 0.93181 |
| Calibrated, multiplicative odds | 0 | 56.54% | 0.049 | 0.91692 |
| Guarded, multiplicative odds | 0 | 56.54% | 0.049 | 0.91692 |

The observed combination event rate was 56.49%. All three source arms passed the prespecified checks. Neither guarded forecast improved both metrics over its matched empirical rule. [All empirical benchmarks and both model settings](team/scores.csv) · [Source-arm checks](team/source_checks.csv) · [Paired loss differences](team/matched.csv)

The raw additive model nearly reproduced the rate of documented dependence. Its greater log loss shows that predicting that rate accurately did not ensure accuracy across the other outcome categories. The prior study selected zero model weight for both rules. A weight learned from one prior trial cannot establish a generally reliable treatment rule.

## Reproduce

From the repository root, use the [shared study environment](../clinical_response_replication/README.md). The calibration reads only the preceding study. Freeze reads the three source arms and their saved fits. Score opens the reserved combination outcomes.

```sh
python research/verify_formulation.py --check-pypi
python research/calibrated_combination/calibrate.py
python research/calibrated_combination/validate.py freeze
python research/calibrated_combination/validate.py score
python research/calibrated_combination/function.py
```

To retrain a saved fit, run `python research/calibrated_combination/fit_regimen.py team neither primary 22`. To verify source counts, download the registry JSON and pass its local path to `python research/calibrated_combination/verify_source.py`. [Study NCT00235716](https://clinicaltrials.gov/api/v2/studies/NCT00235716)
