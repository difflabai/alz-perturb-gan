# Does a community blood-pressure program reduce dementia diagnoses?

In the China Rural Hypertension Control Project, 326 villages were randomized equally to the new program or usual care. Trained community health workers initiated and titrated antihypertensives with physician oversight, aiming for blood pressure below 130/80 mm Hg. Over four years, systolic pressure fell 22.0 mm Hg more with the program. Serious adverse events were less common (risk ratio 0.94, 95% CI 0.91–0.98). This was a test of a care program in adults aged 40 or older with uncontrolled hypertension. [Randomized trial](https://doi.org/10.1038/s41591-025-03616-8)

Investigators adjudicated all-cause dementia in 668 of 14,541 assessed in intervention villages and 734 of 13,594 in usual-care villages. That is 45.9 versus 54.0 diagnoses per 1,000 assessed, a crude difference of 8.06, or about one fewer diagnosis per 124 assessed. The published cluster-aware risk ratio was 0.85 (95% CI 0.76–0.95). A baseline cognitive assessment was unavailable, so these data cannot identify which diagnoses were new or measure individual recovery. The trial did not establish an effect on Alzheimer pathology. [Figure 3 source data](https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-025-03616-8/MediaObjects/41591_2025_3616_MOESM4_ESM.xlsx) · [Trial report](https://doi.org/10.1038/s41591-025-03616-8)

Using all 17,407 and 16,588 people enrolled gives 5.87 fewer **documented** diagnoses per 1,000, counting no additional cases among those without an assessment. Death and incomplete assessment prevent interpreting that number as the difference in full-population dementia risk. The authors’ meta-analysis used a third denominator (15,972 versus 15,072 followed for clinical outcomes), yielding 6.88 fewer per 1,000. Their multiple-imputation analyses continued to favor intervention. Village-level randomization is reflected in the published relative interval. [Supplementary Tables 3, 4 and 7](https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-025-03616-8/MediaObjects/41591_2025_3616_MOESM1_ESM.pdf)

## How well did the forecasts transfer?

Five earlier trials supplied one contrast each. They enrolled different populations, including older hypertensive adults and stroke survivors, and followed them for roughly two to five years. The historical median was closest for the prespecified assessed cohort. The historical mean was closest using all enrolled participants. The challenger was closest using the denominator from Supplementary Table 7. The trial supports organized blood-pressure care in a comparable setting. It provides no individual eligibility rule derived from ML.

| Forecast method | Benefit forecast per 1,000 | Absolute error per 1,000 |
| --- | ---: | ---: |
| No effect | 0.00 | 8.06 |
| Study mean | 5.90 | 2.16 |
| Study median | 7.80 | 0.26 |
| Fixed effects | 4.99 | 3.06 |
| Random effects | 4.99 | 3.06 |
| ParticleGAN primary | 7.77 | 0.28 |
| ParticleGAN challenger | 7.63 | 0.42 |

Positive values indicate a more favorable outcome with the intervention. [Source trials](source_trials.csv) · [Frozen forecasts](https://github.com/difflabai/alz-perturb-gan/commit/84dfd5542bd5bc1efe62fc0e6835f074908ede13) · [All forecast errors](comparison.csv) · [External denominators](external_trial.csv)

## Reproduce the comparison

The experiment used one observation per source trial. It used the same ALZ `unified_v17` formulation and released ParticleGAN 0.16.2 for both transport settings, with seeds 22 and 251 and 3,000 updates per fit. The forecast is the average of the two seed medians, each based on 512 draws. The protocol and then the numerical forecasts were committed before external scoring. All source and target trial reports were already public when this retrospective exercise was designed. Repeated draws and seeds add no independent trials. [Protocol](PROTOCOL.md) · [Shared formulation](../patient_outcomes/formulation.json) · [Fitted weights and training curves](fits/)

From the repository root, install `research/patient_outcomes/requirements.txt`, then run the commands below to reconstruct the training table, reload all four checkpoints and score the external comparison. To retrain, first run `forecast.py prepare`, then `forecast.py fit VARIANT SEED` in the same directory for each variant and seed listed above.

```sh
python research/prevention_offers/forecast.py freeze
python research/prevention_offers/score.py
```
