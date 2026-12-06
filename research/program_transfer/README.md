# Does galantamine delay progression from mild cognitive impairment to dementia?

Neither two-year trial established that galantamine delayed progression from mild cognitive impairment to dementia. In the second trial, 86 of 498 participants receiving galantamine and 107 of 511 receiving placebo had a documented conversion. The time-to-conversion analysis accounted for follow-up and found no significant difference (P = .619).

In two parallel trials, participants with mild cognitive impairment received galantamine (16–24 mg/day after titration) or placebo. We designated GAL-INT-11 as the forecast input and GAL-INT-18 as the independent comparison. Documented conversions favored galantamine by 5.0 and 3.7 per 100 in the respective efficacy populations. The month-24 Kaplan–Meier estimates gave a different picture: 22.9% versus 22.6% in the first trial and 25.4% versus 31.2% in the second. The log-rank P values were .146 and .619. Treatment-emergent adverse events led to discontinuation in 21% versus 9%, and 23% versus 10%. The crude fractions count documented cases and can be distorted by differences in follow-up. Neither trial established better everyday function on the ADCS-ADL/MCI scale. These data give little reason to advance galantamine specifically for dementia prevention in MCI. [GAL-INT-11 report](https://yoda.yale.edu/wp-content/uploads/2023/02/nct00236574.pdf) · [GAL-INT-18 report](https://yoda.yale.edu/wp-content/uploads/2023/02/nct00236431.pdf) · [Joint trial publication](https://pubmed.ncbi.nlm.nih.gov/18322263/)

The other three randomized comparisons address separate decisions. FIND estimated a dementia hazard ratio of 0.75 with vitamin D (95% CI 0.41–1.36). HTA-SADD found no improvement in the adjusted depression score with sertraline. ADMET 2 estimated 8.7 more participants per 100 with any clinician-rated improvement in apathy on methylphenidate at six months, with an interval spanning zero. This last contrast concerns a categorical secondary outcome. [FIND](https://doi.org/10.1093/gerona/glaf077) · [HTA-SADD](https://pubmed.ncbi.nlm.nih.gov/21764118/) · [ADMET 2](https://jamanetwork.com/journals/jamaneurology/fullarticle/2784538)

## Transfer to four independent clinical comparisons

| Treatment | Independent trial and outcome | Unit of benefit | Earlier result | Calibrated forecast | Observed (95% CI) |
|---|---|---|---:|---:|---:|
| vitamin D | [FIND during supplementation](https://doi.org/10.1093/gerona/glaf077), all-cause dementia | −log(HR) | -0.10 | -0.10 | 0.29 (-0.31 to 0.89) |
| sertraline | [HTA-SADD](https://pubmed.ncbi.nlm.nih.gov/21764118/), depression score at 13 weeks | Cornell points | 4.6 | 4.6 | -1.2 (-2.6 to 0.23) |
| methylphenidate | [ADMET 2](https://jamanetwork.com/journals/jamaneurology/fullarticle/2784538), improved apathy at six months | per 100 | 29.6 | 29.6 | 8.7 (-5.5 to 22.4) |
| galantamine | [GAL-INT-18](https://yoda.yale.edu/wp-content/uploads/2023/02/nct00236431.pdf), documented conversion at 24 months | per 100 | 5.0 | 5.0 | 3.7 (-1.2 to 8.5) |

Positive numbers favor treatment. The vitamin D row uses the negative natural logarithm of the published hazard or rate ratio. Other rows retain their clinical units. Binary intervals use Newcombe's method for independent proportions, with the published interval retained when supplied. The model was given only the earlier effect and its precision. [Earlier inputs](index.json) · [Randomized comparison inputs](later.json) · [Forecasts and errors](errors.csv)

## Did model calibration improve prediction?

Calibration on four earlier antibody programs selected zero model weight. Leaving out donanemab raised it to 29%. The unweighted empirical kernel and other fixed methods did better on some error measures here. This small, retrospectively chosen panel supplies insufficient evidence for a general weighting rule.

| Method | Mean absolute error | Root mean squared error |
|---|---:|---:|
| Carry earlier effect forward | 1.707 | 1.897 |
| Zero effect | 1.011 | 1.081 |
| Half the earlier effect | 1.048 | 1.194 |
| Kernel on observed data | 0.953 | 1.196 |
| Linear regression | 1.719 | 2.103 |
| ParticleGAN, all forecasts | 1.028 | 1.178 |
| ParticleGAN challenger | 1.028 | 1.178 |
| ParticleGAN within training range | 1.157 | 1.328 |
| Calibrated shrinkage toward zero | 1.707 | 1.897 |
| Calibrated ParticleGAN mixture | 1.707 | 1.897 |

Errors are in units of the earlier study's standard error, with one vote per program. Both fitted rules use one weight and the same local calibration drugs. The model mixture defaults to the early study outside the development range. The two frozen ParticleGAN variants produced the same forecasts on this panel. The case series is small and was selected retrospectively. Its scores cannot establish accuracy at a new clinic or predict who will benefit. [Weights after omitting each calibration drug](weights.csv) · [Leave-one-program-out errors](scores.csv) · [Sampling uncertainty in paired errors](paired.csv) · [Decision](decision.json)

## Reproduction

The ALZ Unified v17 runs use ParticleGAN 0.16.2, two variants, two seeds per variant and eight drug programs from the other two diseases. The calibration and forecast step reads no later outcomes for the four evaluation programs. Git records that point before numerical scoring. The trial results themselves were public during case selection. [Protocol](PROTOCOL.md) · [Frozen estimates](https://github.com/difflabai/alz-perturb-gan/blob/207e33a901131cb52d128cdd7869a9d256e2fc57/research/program_transfer/forecasts.csv) · [ALZ formulation](../patient_outcomes/formulation.json)

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B research/program_transfer/project.py
python -B research/program_transfer/evaluate.py
python -B research/program_transfer/clinical.py
python -B research/verify_formulation.py --check-pypi
```
