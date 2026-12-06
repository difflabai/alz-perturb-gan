# Does atorvastatin preserve cognition in established Alzheimer’s disease?

The larger LEADe trial gives little reason to add high-dose atorvastatin to donepezil for cognition or global function. It randomized 640 people with mild-to-moderate probable Alzheimer’s disease to 80 mg/day or placebo. The two primary longitudinal comparisons were inconclusive for cognition (ADAS-Cog, p=0.26) and global change (p=0.73). More participants stopped atorvastatin because of adverse events, 56/314 versus 31/325 in the safety population, an excess of 8.3 per 100 (95% CI 3.0–13.7). This evidence addresses adding a statin for established dementia. Cardiovascular indications are a separate decision. [LEADe](https://pubmed.ncbi.nlm.nih.gov/20200346/) · [Absolute event differences](event_differences.csv)

## Why the earlier signal matters

In the smaller ADCLT trial, 63 participants reached the first post-baseline assessment. The authors reported an approximately 3.5-point cognitive advantage at both six and twelve months, with baseline-adjusted p<0.003 and p=0.055 respectively. For the one-year comparison, we used their approximate 3.5-point summary. In LEADe the nominal month-12 contrast was about **0.5 ADAS-Cog points** in favor of atorvastatin (p=0.41). The approximate normal interval is −0.7 to +1.8. The later study gives little support for the two-point average benefit used as our research benchmark. The visit estimate and interval are reconstructed from the published graph and rounded test statistic. The trial's primary longitudinal analysis used all visits. [ADCLT](https://pubmed.ncbi.nlm.nih.gov/15883262/) · [LEADe Figure 2A](https://www.e-ma2.fr/wp-content/uploads/sites/2/2016/01/Feldman-Neurology-2010-1.pdf#page=5) · [Calculations](contrasts.csv)

A separate 406-person trial found that simvastatin lowered LDL cholesterol by 37% while cognition and daily function continued to decline. At 18 months, mean ADAS-Cog worsening was 9.51 points with simvastatin and 8.18 with placebo. Daily-function scores fell by 10.47 and 9.62 points, respectively. Serious adverse events affected 56/204 versus 54/202. For the different decision of whether to continue existing donepezil as dementia becomes moderate to severe, DOMINO-AD reported a 1.9-point average cognitive advantage and 3.0 points less functional impairment over 52 weeks with continuation. [Simvastatin trial, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC3149154/) · [DOMINO-AD](https://pubmed.ncbi.nlm.nih.gov/22397651/)

## Could the prognosis have been better before LEADe?

The primary ParticleGAN forecast was 1.91 ADAS-Cog points and the learned rule retained 81% of the pilot signal, predicting 2.83. Zero benefit gave both the smallest median error and the best distributional score under the primary precision assumption. The later standard error was only 32% of the projected value. Doubling the assumed standard error made ParticleGAN the best on both measures, illustrating how sensitive the ranking was to projected trial precision. A separate readout check varied the pilot benefit from 3.0 to 4.0 points and moved the two plotted markers by up to two pixels each. Zero benefit still won every combination at the primary precision assumption. [Scores](scores.csv) · [Graph sensitivity](figure_sensitivity.csv)

To reproduce the graph reading, extract the month-12 markers from the original 1225 × 1526 image in Figure 2A (PDF page 5). The 0 and 8 ticks are at approximately y=172 and 656. The active and placebo marker centers are at approximately y=390 and 422. The difference is about 0.53 points. We inverted the rounded two-sided p values using a normal approximation in both studies. The approximate ADCLT contrast and its ANCOVA test can differ in adjustment. [Digitization and sensitivity calculation](figure_sensitivity.py)

## Reproduce the forecast

Only the earlier statin trial and eight paired drug programs from the other two diseases enter the forecast. Predict the later trial’s standard error from the median ratio of later to earlier standard errors in those development programs. The ParticleGAN distribution uses four frozen disease-held-out fits (two variants, seeds 22 and 251) trained with ParticleGAN 0.16.2 and the ALZ Unified v17 configuration. A separate linear model learns the fraction of the earlier effect to retain. Its residual variance is calibrated using predictions that each leave out an entire development drug program. No later statin result or sampling precision enters either model. All trial reports were already public. These forecasts apply to study estimates and cannot identify individual responders. [Protocol](PROTOCOL.md) · [Training programs and fitted weights](../confirmation_drift/README.md) · [Formulation](../patient_outcomes/formulation.json)

Use the treatment research environment and run these commands from the repository root. The forecast can be regenerated with the later trial and all scoring files removed.

```sh
python -B research/statin_repurposing/forecast.py
python -B research/statin_repurposing/score.py
python -B research/statin_repurposing/figure_sensitivity.py
python -B research/verify_formulation.py --check-pypi
python -B research/replay_treatment.py
```
