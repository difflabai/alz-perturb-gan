# Brexpiprazole for persistent agitation in Alzheimer’s dementia

At 12 weeks, 96 of 225 people receiving scheduled brexpiprazole and 30 of 116 receiving placebo had at least a 30% reduction in agitation. That corresponds to **168 additional responders per 1,000** (unadjusted 95% interval 61 to 265). The trial enrolled people with agitation that warranted medication after evaluation for reversible causes and a trial of non-drug measures. It gives a short-term estimate for that decision. Effects on memory, independence and long-term survival require separate evidence. [Study 213, Tables 2 and 3](https://jamanetwork.com/journals/jamaneurology/fullarticle/2811629)

| Active arm versus placebo | Adjusted change in agitation relative to placebo, CMAI points (95% CI) | Adverse event recorded as reason for leaving, active vs placebo | Excess per 1,000 (95% interval) |
|---|---:|---:|---:|
| Study 283, fixed 2 mg/day | −3.77 (−7.38 to −0.17) | 6/140 vs 8/136 | −16 (−74 to +40) |
| Study 213, fixed 2 or 3 mg/day | −5.32 (−8.77 to −1.87) | 12/228 vs 5/117 | +10 (−48 to +54) |

Lower Cohen–Mansfield Agitation Inventory (CMAI) scores indicate less agitation. The efficacy populations were 138 vs 131 and 225 vs 116, respectively. In Study 213 the adjusted mean change was −22.6 vs −17.3 points. Somnolence or sedation occurred in 9/226 vs 1/116 in the safety population, an excess of 31 per 1,000 (−12 to +66). The 1 mg arm in Study 283 and a separate flexible-dose study had uncertain effects. The latter estimated −2.34 points (−5.49 to +0.82). [Study 283 registry](https://clinicaltrials.gov/study/NCT01862640?tab=results) · [Study 213 registry](https://clinicaltrials.gov/study/NCT03548584?tab=results) · [Fixed- and flexible-dose trials](https://pubmed.ncbi.nlm.nih.gov/31708380/)

**Dose and tolerability.** A separate 10-week Japanese trial randomized 410 people. Relative to placebo, 1 mg improved CMAI by 3.7 points (95% CI 0.7 to 6.8) and 2 mg improved it by 7.2 points (4.3 to 10.0). Adverse events led 38/149 participants on 2 mg and 14/112 on 1 mg to discontinue, an excess of 130 per 1,000 (33 to 220). The placebo count was 25/149. The two doses share a placebo group. The different populations, dosing and follow-up limit transfer of these numbers to an individual. The U.S. label covers scheduled use for agitation associated with dementia due to Alzheimer’s disease and carries a boxed warning about increased mortality in older adults with dementia-related psychosis. [Japanese trial](https://doi.org/10.1002/alz.14282) · [U.S. label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=2d301358-6291-4ec1-bd87-37b4ad9bd850)

## Forecasting the independent trial

We used 11 historical pairs from 14 trials of three cholinesterase inhibitors. The historical trials measured ADAS-Cog, whereas brexpiprazole was studied for agitation on the CMAI. Each pair contributes an earlier effect and a second effect, both divided by the earlier standard error and oriented toward benefit. Ingredients have equal total weight. The new drug program was excluded from fitting. The public confirmation outcome was known when this retrospective test was designed. [Protocol](PROTOCOL.md) · [Historical trials](history.csv)

| Method | Forecast (CMAI points) | Absolute error (CMAI points) |
|---|---:|---:|
| No added efficacy | 0.000 | 5.320 |
| Carry earlier effect forward | -3.770 | 1.550 |
| Half the earlier effect | -1.885 | 3.435 |
| Ridge regression | -2.605 | 2.715 |
| Kernel regression on observed pairs | -5.596 | 0.276 |
| ParticleGAN primary | -5.764 | 0.444 |
| ParticleGAN challenger | -5.764 | 0.444 |

The observed confirmation estimate was **-5.320**. Leaving out one whole ingredient at a time selected **kernel regression on observed pairs** as the simple reference. The primary forecast improved on carrying the earlier trial forward. Kernel regression on observed historical pairs, selected before scoring, was closer still. The earlier trial’s standardized effect (2.05) fell below the historical range (2.25 to 6.76), making both conditional estimates extrapolations. The two ParticleGAN variants gave identical draw hashes within each seed in this experiment. The two seeds are computational repeats. [Forecasts by seed and historical errors](locked.json) · [All scored methods](scores.csv)

The estimated change in benefit from the earlier to the later trial was +1.550 (-3.440 to +6.540) in CMAI points oriented toward benefit. This approximate 95% interval combines the standard errors of two independent trial estimates. Carrying forward the earlier absolute harm difference missed the later estimate by 25.9 per 1,000. The model trained on efficacy alone. These aggregate trials cannot identify individual responders. [Effect estimates and intervals](effects.json) · [Additional clinical counts and sources](clinical_inputs.csv)

## Reproduce

From the repository root, install the study requirements and run the integrated replay. It reconstructs the historical trial pairs, reloads four checkpoints, verifies their generated draws and reproduces six result files byte for byte.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
python -B research/replay_treatment.py
```

For a fresh training run in a separate checkout, run `python -B research/benefit_harm_transfer/model.py fit primary 22` after setting `OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1`. Both variants use ParticleGAN 0.16.2 and the shared ALZ Unified v17 settings, 3,000 updates and seeds 22 and 251. Each seed generates 4,096 simulated historical pairs. The learning-curve measurements at 300, 1,000 and 3,000 updates use training data only. [Formulation](../patient_outcomes/formulation.json) · [Checkpoints and training records](fits) · [ParticleGAN release](https://pypi.org/project/particlegan/0.16.2/)
