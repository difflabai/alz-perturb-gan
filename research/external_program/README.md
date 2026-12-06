# Did solanezumab preserve cognition or daily function in mild Alzheimer’s disease?

In EXPEDITION 3, solanezumab missed the primary cognitive endpoint. ParticleGAN forecast 0.18 fewer points of worsening on the secondary CDR-SB scale over 80 weeks. The measured difference was 0.34 points. Using the four historical effects directly gave the same forecast to two decimal places.

## What the randomized trials measured

EXPEDITION 3 randomized 2,129 people with mild dementia and biomarker-confirmed Alzheimer’s disease to 400 mg intravenous solanezumab or placebo every four weeks. The ADAS-Cog14 difference was −0.80 points at week 80 (95% CI −1.73 to 0.14). The prespecified testing sequence therefore treated subsequent cognitive and functional outcomes as descriptive. MRI identified new edema or effusion lesions in one solanezumab recipient and two placebo recipients. [EXPEDITION 3 primary report](https://doi.org/10.1056/NEJMoa1705971)

In the investigators’ harmonized analyses of mild dementia, CDR-SB worsening on solanezumab and placebo was 1.80 and 1.81 points in EXPEDITION 1, 1.62 and 1.99 in EXPEDITION 2, and 1.87 and 2.21 in EXPEDITION 3. Daily function declined in both arms of EXPEDITION 3, by 7.39 and 8.76 ADCS-ADL points. These secondary differences give the scale of measured decline. The trials do not establish a cognitive treatment benefit for this dose. [Investigators’ analysis of participant data, Table 2](https://doi.org/10.1002/alz.13031) · [Earlier trials](https://doi.org/10.1056/NEJMoa1312889)

The separate A4 prevention trial enrolled cognitively unimpaired adults with elevated brain amyloid. At 240 weeks, solanezumab also missed the primary cognitive endpoint in that population (PACC difference −0.30, 95% CI −0.82 to 0.22). That endpoint and population lie outside the CDR-SB forecast. [A4 primary report](https://doi.org/10.1056/NEJMoa2305032)

## Could the earlier trial predict the later result?

The EXPEDITION 1 estimate was 0.01 CDR-SB points of decline averted. We approximated its SE from the two reported arm SEs because their covariance was unavailable. The historical prior pulled that nearly null estimate toward the later 0.37- and 0.34-point differences. The model’s average error improved on the empirical prior by 0.00004 CDR-SB points per 78 weeks. EXPEDITION 1 and 2 were concurrent sister studies, and several historical antibody results postdate these trials. The historical priors use four trial effects from other drugs and update their forecasts using the earlier result for the new drug. The zero-benefit and own-trial forecasts serve as direct references. [Frozen numerical forecasts](frozen.csv) · [Trial-level errors](scored.csv)

| Forecast | CDR-SB points of decline averted at 80 weeks | Mean absolute error¹ |
| --- | ---: | ---: |
| Zero benefit | 0.0000 | 0.34613 |
| Earlier trial of the same drug | 0.0100 | 0.33637 |
| Gaussian historical prior | 0.1678 | 0.18253 |
| Four observed historical effects | 0.1793 | 0.17127 |
| ALZ unified_v17 primary | 0.1794 | 0.17124 |
| ALZ unified_v17 challenger | 0.1794 | 0.17124 |

¹ Errors use CDR-SB points per 78 weeks. Both frozen transport settings produced the same forecasts to the recorded precision. The table averages within one external drug program. Public results were available when we selected this program, which limits inference about future trials. [Comparison](comparison.csv) · [Prespecified computation](PROTOCOL.md)

## Reproduce the comparison

Each project uses the same ALZ unified_v17 formulation and the released ParticleGAN 0.16.2. We reused both seeds from each of four historical training folds for each transport setting. Every historical drug appears in three of the four folds. We weighted the resulting distribution by the likelihood of the new drug’s early-trial estimate. The empirical reference applies the same weighting directly to the four observed historical effects. These draws all come from four historical trials. [Formulation](../patient_outcomes/formulation.json) · [Historical anchors](../trial_replication/anchors.csv) · [Checkpoint and draw hashes](checkpoint_receipts.csv)

From the repository root, use the pinned patient-outcomes environment and run the following commands. The first reads only the historical fit inputs, weights and early-trial observation. The second joins the frozen forecasts to the later outcomes. The integrated replay checks the generated files against the committed versions. [Early trial](early_trial.json) · [Later trials](later_trials.json)

```sh
python -m pip install -r research/patient_outcomes/requirements.txt
python research/external_program/freeze.py
python research/external_program/score.py
```
