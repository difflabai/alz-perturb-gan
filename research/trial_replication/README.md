# Can one antibody trial predict the next in early Alzheimer’s disease?

ParticleGAN underestimated the measured benefit of lecanemab in CLARITY AD and of donanemab in TRAILBLAZER-ALZ 2. A Gaussian empirical-Bayes forecast had the lowest mean error across four drug programs. The directly randomized evidence supports studying how to preserve daily function while reducing treatment harms.

## Effects on patients and treatment harms

| Independent confirmation | Weeks | CDR-SB points of decline averted, observed (95% CI) | Earlier same-drug trial forecast | ParticleGAN forecast |
| --- | ---: | ---: | ---: | ---: |
| Lecanemab, CLARITY AD | 79 | 0.45 (0.23 to 0.67) | 0.40 | 0.26 |
| Aducanumab, EMERGE | 78 | 0.39 (0.09 to 0.69) | −0.03 | 0.23 |
| Donanemab, TRAILBLAZER-ALZ 2, low/medium tau | 76 | 0.67 (0.40 to 0.95) | 0.36 | 0.26 |
| Gantenerumab, GRADUATE II | 116 | 0.19 (−0.17 to 0.55) | 0.31 | 0.46 |

These are differences in average worsening at the reported trial horizons. Participants in both arms worsened on average in all four trials. ENGAGE and EMERGE disagreed even on the sign of the high-dose aducanumab estimate. Differences in tau eligibility and dosing also limit comparisons across antibodies. [Reported contrasts, arm means and sources](confirmations.csv) · [Forecasts at each trial horizon](clinical_effects.csv)

**Lecanemab.** In CLARITY AD, CDR-SB increased 1.21 points on lecanemab and 1.66 on placebo over 18 months. The difference on the ADCS-MCI-ADL scale favored lecanemab by 2.0 points (95% CI 1.2 to 2.8). Amyloid-related imaging abnormalities with edema or effusion (ARIA-E) occurred in 12.6% versus 1.7%. Among APOE ε4 homozygotes, the corresponding counts were 46/141 (32.6%) and 5/133 (3.8%). The aggregate benefit does not resolve the benefit–harm balance within this subgroup. [CLARITY AD](https://doi.org/10.1056/NEJMoa2212948) · [Genotype-specific safety observations](https://pmc.ncbi.nlm.nih.gov/articles/PMC11084061/)

**Donanemab.** In the low/medium tau group, instrumental activities of daily living favored donanemab by 1.83 points at 76 weeks (95% CI 0.91 to 2.75). In the full safety population, ARIA-E occurred in 24.0% on donanemab and 1.9% on placebo. A separate randomized comparison tested a change in dose escalation. By week 24, 29/212 (13.7%) on modified titration and 49/207 (23.7%) on standard titration had ARIA-E, an absolute reduction of 10 per 100 treated. Amyloid lowering was comparable. Equivalent preservation of cognition and daily function between the titration schedules remains unestablished. [TRAILBLAZER-ALZ 2](https://doi.org/10.1001/jama.2023.13239) · [Randomized titration trial](https://doi.org/10.1002/alz.70062) · [76-week follow-up](https://pmc.ncbi.nlm.nih.gov/articles/PMC12413699/)

**Where ML has helped measure benefit.** An independent analysis trained a gradient-boosted progression model on placebo patients from the elenbecestat trials and used its baseline prediction as a covariate in two lecanemab trials. In CLARITY AD, adding the MRI-informed covariate reduced the standard error of the treatment contrast from 0.111 to 0.100 CDR-SB points, a reported 19.1% reduction in variance. This is evidence for improving the precision of a randomized group comparison. Treatment choice for an individual would require evidence on how benefit and harm vary with that individual's characteristics. [Prognostic covariate study, Table 2](https://doi.org/10.1002/alz.70045)

## What the model learned

Each forecast starts with a randomized trial of the drug under evaluation. ParticleGAN learned the distribution of effects from the three other drugs’ anchor trials. We then weighted its draws by how well they agreed with the first trial of the drug under evaluation. We committed the numerical forecasts before scoring 4 separate confirmation trials. All results were already public when we chose this retrospective design. [Frozen protocol](PROTOCOL.md) · [Training trials](anchors.csv) · [Frozen forecasts](forecasts.csv)

| Forecast | Mean absolute error | Direction agreement |
| --- | ---: | ---: |
| Earlier trial of the same drug | 0.21705 | 75.0% |
| Zero effect | 0.41242 | 0.0% |
| Gaussian empirical-Bayes prior | 0.21647 | 100.0% |
| Three-point empirical prior | 0.23698 | 100.0% |
| Unified v17 primary | 0.23698 | 100.0% |
| Unified v17 challenger | 0.23698 | 100.0% |

Error is measured in CDR-SB points per 78 weeks. Each drug program contributes equally after averaging its confirmation trials. The primary model’s error minus the best reference was +0.0205 (paired whole-program bootstrap 95% interval -0.0131 to +0.0715). The two transport settings returned identical forecasts to the stored precision. Neither met the frozen requirement for a 10% error reduction and a paired upper bound below zero. The interval uses only four independent programs and treats the selected reference as fixed. [Program errors](program_errors.csv) · [Scores](scores.json)

Two pairs were concurrent sister trials. Normalizing the effects to 78 weeks assumes linear change across observation periods of 76 to 116 weeks. Published contrasts at their original horizons are in the first table. The empirical prior closely reproduced the neural forecast with only three observed support points. Individual treatment-response predictions require patient-level validation.

## Reproduce the result

All 16 fits used the shared ALZ conditional architecture with ParticleGAN 0.16.2 and the Unified v17 recipe. Each of the four programs has two independent seed initializations (22 and 251) and two transport settings. Training used 3,000 updates, 64 particles, latent dimension 16 and batch size 64. Effective generator, critic and prior learning rates were 0.014, 0.021 and 0.0406. Jitter was 0.15 during fitting and 0.25 when drawing predictions. The two epsilon/rho settings were 0.35/6 and 0.45/7.5. The training curves at 300, 1,000 and 3,000 updates measure fit to the three historical anchors. [Shared ALZ configuration](../patient_outcomes/formulation.json) · [Per-fit metadata and inference weights](fits) · [Released wheel](https://pypi.org/project/particlegan/0.16.2/)

Independent refits using only the four anchor rows reproduced all 16 sets of inference weights, per-fit metadata and the frozen forecast file exactly.

From the repository root, install the pinned research dependencies in a Python 3.11 environment and replay the checkpoints. The replay verifies each stored forecast, reconstructs the input effects from the published estimates or arm counts, and rebuilds both scoring tables. Pass `--refit` to fit all 16 models from scratch.

```sh
python -m pip install -r research/patient_outcomes/requirements.txt
python research/trial_replication/reproduce.py
```
