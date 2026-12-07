# Blood-pressure treatment and four-year dementia outcomes

A physician-supervised hypertension program delivered by village health workers reduced four-year dementia diagnoses in rural Chinese adults with uncontrolled hypertension. Among those assessed, 668 of 14,541 in program villages (4.59%) and 734 of 13,594 in usual-care villages (5.40%) had dementia. That difference is about eight fewer diagnoses per 1,000 people assessed. The estimate accounting for village randomization and geographic strata was RR 0.85 (95% CI 0.76–0.95). Additional baseline adjustment gave 0.88 (0.79–0.98). The trial supports this care program in similar settings. Its endpoint was all-cause dementia. Baseline cognitive testing across the cohort would be needed to establish who developed a new deficit or recovered an existing one. [Randomized trial](https://pubmed.ncbi.nlm.nih.gov/40258956/) · [Outcomes and adjustments](https://www.nature.com/articles/s41591-025-03616-8/tables/3)

## What the program delivered

CRHCP assigned 326 villages, 163 per group, enrolling 17,407 and 16,588 people aged 40 or older. Trained local providers adjusted antihypertensives with physician supervision toward a pressure below 130/80 mm Hg. At 48 months, mean pressure was 127.6/72.6 versus 147.7/81.0 mm Hg, with an average of 3.0 versus 1.2 antihypertensive medicines. The change from baseline differed by 22.0 mm Hg systolic and 9.3 mm Hg diastolic. The trial estimates the effect of the whole program. [Exposure and adherence](https://www.nature.com/articles/s41591-025-03616-8/tables/2) · [Participant flow](https://www.nature.com/articles/s41591-025-03616-8/figures/1)

Deaths occurred in 7.3% versus 8.4%. The dementia-or-death composite was 12.1% versus 14.1% (RR 0.86, 95% CI 0.81–0.92). Serious adverse events occurred in 35.7% versus 38.2%. Symptomatic hypotension was reported in 1.16% versus 0.94% (RR 1.20, 0.89–1.62), injurious falls in 0.96% versus 0.95% (RR 1.01, 0.80–1.28). The intervals for symptomatic hypotension and injurious falls allow both lower and higher risk. [Trial safety table](https://www.nature.com/articles/s41591-025-03616-8/tables/3)

Cognitive assessments were available for 83.5% and 82.0% of enrollees. The trial reported 1,435 and 1,516 lost to follow-up, and mortality also limited cognitive ascertainment. Covariate-adjusted dementia RRs under two missing-outcome models were 0.88 (0.81–0.95) and 0.89 (0.80–0.98). The Functional Activities Questionnaire averaged 2.4 versus 2.6 on its 0–30 scale (lower is better), with a median of zero in both groups. A baseline and a subsequent measure of dependence would help determine whether the program preserves an individual's ability to manage daily activities. At seven years, after three additional years of observation, the investigators reported 8.85% versus 10.55% with dementia (adjusted RR 0.85, 0.78–0.91). These are conference results from the same villages. [Supplementary Tables 3–5](https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-025-03616-8/MediaObjects/41591_2025_3616_MOESM1_ESM.pdf) · [Seven-year investigator report](https://www.escardio.org/news/press/press-releases/long-term-intensive-blood-pressure-control-reduces-dementia-risk/)

## Can SPRINT predict the program benefit?

SPRINT MIND randomized 9,361 higher-cardiovascular-risk adults without diabetes or previous stroke to systolic targets below 120 or 140 mm Hg. Over median follow-up of 5.11 years the trial recorded 149 probable dementia cases in 20,569 intensive-treatment person-years and 176 in 20,378 standard-treatment person-years. Its hazard ratio was 0.83 (0.67–1.04). The mild cognitive impairment outcome favored intensive treatment (HR 0.81, 0.69–0.95). During extended follow-up, probable dementia occurred in 248 versus 293 participants (HR 0.86, 0.72–1.02). SPRINT's lower target increased serious hypotension and acute kidney injury. These differences in targets, background care, population, ascertainment and timing matter when applying SPRINT to another community. [SPRINT MIND](https://pubmed.ncbi.nlm.nih.gov/30688979/) · [Extended follow-up](https://pubmed.ncbi.nlm.nih.gov/39819096/) · [SPRINT safety](https://doi.org/10.1056/NEJMoa1901281)

We fit ParticleGAN to the intensive-arm share among US dementia cases and among person-years. The observed shares were 45.85% and 50.23%. Their odds ratio gives an empirical incidence rate ratio of 0.839. Each method received the same Chinese usual-care risk as an input. The four-year diagnosis risks and some subgroup results were public and known when the analysis was designed. The [protocol](PROTOCOL.md) and source model checkpoints were committed before scoring. This is a retrospective comparison.

| Source rule | Predicted four-year program risk | Overall error per 1,000 | Mean subgroup error per 1,000 |
| --- | ---: | ---: | ---: |
| ParticleGAN primary | 5.40% | 8.06 | 8.09 |
| ParticleGAN challenger | 5.40% | 8.06 | 8.09 |
| Usual care alone | 5.40% | 8.06 | 8.09 |
| Empirical SPRINT rate ratio | 4.53% | 0.65 | 3.97 |
| Half the empirical log effect | 4.94% | 3.51 | 4.15 |
| Published SPRINT hazard ratio | 4.48% | 1.12 | 4.18 |

Both model settings produced the same thresholded assignment fractions in the two conditions at 750, 1,500 and 3,000 updates, giving a rate ratio of 1.0. The primary missed the advancement rule. Mapping the empirical contrast through proportional hazards instead yields 4.55%. At seven years the empirical rule predicts 8.85% after rounding and ParticleGAN predicts 10.55%. Individual calibration would require participant-level outcomes in a new cohort. [Inputs, checkpoints and forecasts](results.json)

## Would prioritizing older people or higher pressures help?

![Published cluster-aware intervals and observed versus forecast dementia diagnoses in five groups](dementia.png)

| Chinese subgroup | Program | Usual care | Program minus usual care, per 1,000 assessed | Published RR (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| Age ≥69 | 382/3,670 | 390/3,532 | −6.3 | 0.93 (0.80–1.10) |
| Age <69 | 286/10,871 | 344/10,062 | −7.9 | 0.78 (0.65–0.93) |
| Systolic BP ≥157.2 mm Hg | 351/6,135 | 344/5,139 | −9.7 | 0.84 (0.72–0.98) |
| Systolic BP <157.2 mm Hg | 317/8,406 | 390/8,455 | −8.4 | 0.83 (0.71–0.95) |

For a hypothetical 250 program places per 1,000 eligible, a common SPRINT relative effect predicts that prioritizing age ≥69 would avert 2.29 more diagnoses per 1,000 than random offers. Using the observed stratum-specific differences gives 1.58 fewer diagnoses with age priority versus 1.87 fewer with random offers, a difference of −0.29 per 1,000 eligible. Prioritizing the higher-pressure group gives 2.43 versus 2.24 fewer, a difference of +0.20. Each comparison uses its own common distribution of assessed participants across the two arms. Age and pressure partitions overlap, and their standardized estimates can differ from the crude trial difference.

The reported interaction P values were 0.106 for age and 0.735 for pressure. The source workbook provides marginal subgroup results without individual or village assignments. A cluster-valid joint uncertainty interval for the allocation comparison requires those data. These results give insufficient grounds for restricting program access by either cutoff. A new implementation study could measure baseline cognition, independent living, death and symptomatic hypotension and compare fixed-capacity offer strategies with village-level uncertainty. [Authors’ subgroup data](https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-025-03616-8/MediaObjects/41591_2025_3616_MOESM4_ESM.xlsx)

## Reproduction

From the repository root, run the following commands with NumPy, PyTorch, ParticleGAN 0.16.2, openpyxl and Matplotlib installed. The source check downloads the investigators' table and workbook. Each refit validates the installed ParticleGAN sources against the current PyPI wheel and checks every archived model tensor, checkpoint summary and final draw. The research formulation is byte-identical to the ALZ Unified v17 reference.

```bash
python -B research/blood_pressure/sources.py
for setting in primary challenger; do
  for seed in 22 251; do
    python -B research/blood_pressure/fit.py "$setting" "$seed"
  done
done
python -B research/blood_pressure/score.py
python -B research/blood_pressure/figure.py
python -B research/build.py --check
```
