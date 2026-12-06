# Does daily vitamin D prevent a dementia diagnosis in older adults?

In the Finnish Vitamin D Trial (FIND), **27 of 1,663** participants assigned vitamin D and **18 of 829** assigned placebo received a dementia diagnosis during a mean 4.2 years. The pooled hazard ratio was 0.75 (95% CI 0.41–1.36). That interval is compatible with a sizeable benefit and with harm.

## What the trials measured

WHIMS randomized postmenopausal women in its calcium and vitamin D trial. The cognitive subset received 1,000 mg calcium plus 400 IU vitamin D daily or placebo. Over approximately 7.8 years, probable dementia occurred in 39/2,034 versus 37/2,109 (HR 1.11, 95% CI 0.71–1.74). Calcium was part of the active regimen and personal supplement use was permitted. This had neither the exposure nor the ascertainment used in FIND. [WHIMS cognitive analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC3521077/)

In FIND, 18/829 placebo recipients, 14/832 taking 1,600 IU/day and 13/831 taking 3,200 IU/day developed registry-recorded dementia during the supplementation period. Combining the two active arms was a secondary analysis in the original paper. Across doses, the observed rates were 3.83 versus 5.22 diagnoses per 1,000 person-years. The dose-specific HRs were 0.77 (0.38–1.55) and 0.72 (0.35–1.48). Only 29 of the 45 diagnoses were Alzheimer’s disease. For AD specifically, the pooled HR was 0.68 (0.32–1.43). Extended follow-up in the same cohort captured 131 dementia diagnoses over a mean 7.7 years, pooled HR 0.87 (0.59–1.28). The 550-person laboratory subset already averaged 74.8 nmol/L of 25-hydroxyvitamin D at baseline. The trial excluded people with conditions including hypercalcemia, kidney stones and renal failure. Evidence in profound deficiency or established dementia remains limited. [FIND, Table 2 and extended follow-up](https://doi.org/10.1093/gerona/glaf077) · [Observed event rates](absolute_rates.csv)

## Does increasing the daily dose improve prevention?

The direct comparison of randomized doses yielded 13 recorded diagnoses among 831 people assigned 3,200 IU/day versus 14 among 832 assigned 1,600 IU/day. The crude difference was **1.2 fewer diagnoses per 1,000 assigned** (Newcombe 95% CI 14.1 fewer to 11.7 more). There were eight versus nine recorded AD diagnoses. These comparisons retain the assigned denominators and do not adjust for censoring. In the parent FIND trial, the placebo, 1,600-IU and 3,200-IU groups reported zero, one and one hypercalcemia cases and seven, three and six urinary tract stone cases, respectively. That small number of diagnoses provides little basis for escalating the dose for dementia prevention. [Exploratory dose comparison](clinical_contrast.csv) · [Parent trial safety data](https://ajcn.nutrition.org/article/S0002-9165%2822%2900253-2/fulltext)

## What could change prevention research

The independent VITAL cognitive studies tested 2,000 IU daily. Among 3,424 telephone and 794 in-person participants, the pooled difference in annual change in global cognitive score was 0.01 standard units (95% CI −0.01 to 0.02). Those measured scores complement FIND’s infrequent diagnoses. The trials give little reason to prioritize broad supplementation of vitamin-D-replete adults for preserving cognition. They leave the value of correcting deficiency for other clinical indications open. [VITAL cognitive studies](https://doi.org/10.1038/s41598-021-02485-8)

For a different prevention decision in adults with hypertension, SPRINT MIND found 14.6 versus 18.3 cases of mild cognitive impairment per 1,000 person-years with the intensive versus standard systolic blood-pressure target. Participants had no diabetes or history of stroke. Probable dementia remained uncertain at extended follow-up (HR 0.86, 95% CI 0.72–1.02). This is a separate randomized comparison for vascular-risk research. [SPRINT MIND](https://pubmed.ncbi.nlm.nih.gov/30688979/) · [Extended follow-up](https://pmc.ncbi.nlm.nih.gov/articles/PMC11737843/)

## Could the model predict the independent trial?

A model trained on fracture and COPD programs forecast an HR of 0.99. The Finnish estimate was imprecise and the WHIMS input fell below the range of all eight training programs. Neither ParticleGAN setting passed the comparison against all five simple forecasts. A ratio below one favors vitamin D. The last column is mean absolute error in units of each earlier trial’s standard error. [Forecasts](https://github.com/difflabai/alz-perturb-gan/commit/fe5727ccfcd018db0392cff4b846a5c094eb75ac) · [Holdout outcomes](holdout.csv) · [Protocol](PROTOCOL.md)

| Forecast | Predicted supplement ratio | Error in log ratio | Error across four held-out drug programs |
| --- | ---: | ---: | ---: |
| ParticleGAN primary | 0.987 | 0.274 | 1.448 |
| ParticleGAN challenger | 0.987 | 0.274 | 1.448 |
| No effect | 1.000 | 0.288 | 2.039 |
| Earlier estimate | 1.110 | 0.392 | 1.234 |
| Half the earlier log effect | 1.054 | 0.340 | 1.471 |
| Linear regression | 1.591 | 0.752 | 1.878 |
| Kernel on measured programs | 0.861 | 0.138 | 1.323 |

Each model trained on eight drug programs from the other two diseases. A drug with multiple confirmation trials contributed one precision-weighted summary. No program from this disease entered training. Both settings used ParticleGAN 0.16.2 with the ALZ Unified v17 training implementation, two seeds, 3,000 updates and 4,096 generated draws per fit. Those draws add no clinical observations. The receipt field `training_patients` counts **eight drug programs** here. Earlier and later labels identify the anchor and validation studies, including some sister trials that ran concurrently. The source trials cover selected drug programs with different clinical endpoints. [Source trial rows](development_trials.csv) · [Independent estimates](vitamin_d_outcomes.csv)

As an illustration of precision, a study resembling the FIND during supplementation analysis would require approximately 14.7 times its information to detect a 20% relative reduction with 80% power at two-sided 0.05. At the same event rate, follow-up and dispersion this corresponds to roughly 36,760 participants. This scales the published uncertainty and does not account for changes in recruitment or care. [Assumptions and sensitivity to effect size](precision.csv)

## Reproduction

Use the participant-model environment and run the following from the repository root. The first command verifies the development tables against their published commits and the primary clinical estimate against the source article. Forecasting uses only the stored earlier estimates, the eight development programs, and four saved checkpoints.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
python -B research/vitamin_d_transfer/snapshots.py
python -B research/vitamin_d_transfer/forecast.py
python -B research/vitamin_d_transfer/score.py
python -B research/vitamin_d_transfer/rates.py
python -B research/vitamin_d_transfer/clinical_contrast.py
python -B research/verify_formulation.py --check-pypi
```

For a fresh fit, use `research/vitamin_d_transfer/train.py fit SETTING SEED` with each of `primary` and `challenger` and seeds 22 and 251 in a separate checkout. The repository-wide replay reproduces forecasts and scores with `python -B research/replay_treatment.py`.
