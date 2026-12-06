# How often did a large loss of daily function follow home exercise in Alzheimer’s disease?

A seven-point decline in daily function occurred in **1/12** assessed home-exercise participants and **7/14** usual-care participants at week 24. Among the eight people with this decline, five also lost ability in walking, toileting or bathing and three reported worse quality of life.

Use direct questioning about everyday activities and quality of life when following similar exercise programs. The source-only model underestimated the frequency of large declines. The small randomized result supports a larger functional study.

## What the seven points mean

Ritchie and colleagues compared caregiver ratings with ADCS-ADL change in two semorinemab trials. At week 49 in Lauriet, people whose caregivers described function as somewhat worse had lost an average of 7.0 points (SD 8.5). Those described as unchanged had lost 2.7 points (SD 4.5). In early AD in Tauriel, the corresponding averages were 5.2 and 2.0. The groups overlap, the anchor was assessed later than the exercise trial endpoint, and individual exercise participants had no corresponding caregiver global rating. We used seven points as a reference and tested other thresholds. [Caregiver anchor analysis, Table 1](https://doi.org/10.1002/alz.084155)

The German pilot randomized 15 people per arm. Seated home leg exercise was prescribed for 30 minutes three times weekly for 12 weeks alongside stable medication. Week 24 was 12 weeks after training ended. The adverse risk difference among measured participants was −41.7 percentage points (95% CI −65.9 to −6.0). Three exercise participants and one control lacked the week-24 ADCS-ADL score. Assigning those four every possible outcome gives a sample risk difference from −46.7 to −20.0 points. Those bounds address missing outcomes, while the confidence interval describes sampling uncertainty among measured participants. Other thresholds also favored exercise. The small pilot had limited ability to characterize infrequent harms. [Holthoff et al. and participant data](https://doi.org/10.1371/journal.pone.0121478) · [Threshold sensitivity](contrasts.csv)

Among the 18 assessed participants with smaller losses or gains, one lost ability on one or more of the three basic activity items and four reported lower quality of life. The activity items contribute to the ADCS-ADL total, while quality of life came from a separate patient questionnaire. For the latter, any decrease counted, including one point. A larger exercise study could follow both outcomes and ask caregivers about perceived change directly. These data cover daily function over six months and cannot establish restoration of memory. [Linked counts by treatment arm](collateral.csv)

## Could the model identify who would fall short?

The observed adverse outcome rate was 30.8% among 26 measured trial participants. Brier score is the average squared error of the probability forecast, where lower is better. A model predicting the same risk for everyone has AUROC 0.5. [All scores](scores.csv) · [Paired uncertainty versus each comparator](comparisons.csv)

| Forecast | Average predicted risk | Brier score | AUROC |
| --- | ---: | ---: | ---: |
| ParticleGAN, direct | 18.4% | 0.2671 | 0.372 |
| ParticleGAN, anchored | 11.4% | 0.2469 | 0.698 |
| ParticleGAN challenger, direct | 18.4% | 0.2671 | 0.372 |
| ParticleGAN challenger, anchored | 11.4% | 0.2469 | 0.698 |
| Source logistic regression | 15.3% | 0.2392 | 0.226 |
| Observed source events, weighted | 14.4% | 0.2371 | 0.601 |
| Observed source changes, weighted | 14.4% | 0.2371 | 0.601 |
| Source prevalence | 15.2% | 0.2374 | 0.500 |

Neither primary readout passed the rule requiring lower Brier error than every simple comparator with the paired intervals excluding zero. Both ParticleGAN settings yielded the same recorded probabilities here. Training used measured pairs in a separate cohort. We reused the four published forward checkpoints, two settings and two seeds, on ParticleGAN 0.16.2 with the byte-identical Alzheimer’s Unified v17 formulation. The anchored readout transfers generated within-person changes to a participant’s actual starting score. These are model draws from the training data distribution. The patient counts above come from the trials. [Original fits and source studies](../functional_transport/README.md) · [Frozen probabilities](https://github.com/difflabai/alz-perturb-gan/commit/7d24e08c3c1ec48eed92fc1f83ab9dd2438b06db) · [Protocol](PROTOCOL.md)

## Reproduce

From a Python 3.11 environment, install the pinned study dependencies with `python -m pip install -r research/meaningful_change/requirements.txt`. Run `python -B research/replay_treatment.py` for the complete audit. To reproduce this analysis alone with the checked-in development pairs and target inputs, run the following commands. The score step retrieves and checks the public clinical data by SHA-256.

```sh
python -B research/meaningful_change/forecast.py
python -B research/meaningful_change/score.py
```
