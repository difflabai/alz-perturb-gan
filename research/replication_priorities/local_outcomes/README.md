# Can a small local sample improve treatment forecasts?

The forecast with the smallest average error used the earlier trial’s observed event rates and 25 completed outcomes per arm from the trial being predicted. Across 11 comparisons from 10 source families, its error was **8.98 percentage points**. Giving the ParticleGAN forecasts the same weight gave 9.09 points. The advantage of adding local data depended on where the remaining patients came from. Using 25 outcomes per arm from an intermediate study to update earlier trial rates increased error in all three separate trials.

## Predicting the remaining participants in the same trial

Errors are root mean squared errors for the active-minus-comparator event difference in percentage points. Lower is better. The fixed blend gives each historical arm rate the weight of 20 observations. The learned blend chooses that weight using only the other two diseases. Diseases and source families receive equal weight at their respective levels. Two osteoporosis comparisons share a HORIZON source family. These trials cover different clinical endpoints, so the all-disease figure describes forecasting performance.

| Trial setting | Earlier rates alone | Local rates alone | Earlier rates + local, fixed | ParticleGAN + local, fixed | ParticleGAN + local, learned |
| --- | ---: | ---: | ---: | ---: | ---: |
| All three diseases | 10.04 | 11.40 | 8.98 | 9.09 | 9.31 |
| Alzheimer’s | 8.56 | 10.57 | 7.56 | 7.62 | 7.62 |
| COPD | 13.53 | 13.90 | 11.95 | 12.03 | 12.53 |
| Osteoporosis | 6.79 | 9.24 | 6.48 | 6.70 | 6.70 |

With the learned weight on both forecasts, the earlier observed rates gave 9.14 points of error versus 9.31 for ParticleGAN, and had lower error in each held-out disease. The fitted weights were 20 for Alzheimer’s and osteoporosis and 80 for COPD for both anchors. For the fixed blend of earlier counts, the equally arm-weighted individual Brier score was 0.11330, versus 0.11333 for the fixed ParticleGAN blend and 0.11486 for the local sample alone. Dropping the case-management treatment-start endpoint gave 8.37 and 8.43 points for the two fixed blends. These differences are descriptive across the selected trials. [Aggregate results](accuracy.csv) · [Held-out-disease fitting](weights.csv)

All 11 comparisons had enough outcomes to sample 25 per arm. Ten were eligible at 50, eight at 100, and five at 200. On the same eight comparisons eligible through 100, the fixed raw-rate blend gave 6.36, 5.96 and 5.65 points of error at 5, 25 and 100 per arm, respectively. The earlier trial alone gave 6.17, 6.26 and 7.04. As the sample grows, the group remaining for evaluation also shrinks. The first tested size at which local rates alone beat historical rates was 25 for rivastigmine patch nausea and home-ventilation deaths, 50 for case-manager treatment starts and 100 for brexpiprazole stops. Seven comparisons had no crossing in the sizes available. [All local sample sizes](trial_curves.csv) · [Results by comparison](crossings.csv)

## Predicting a third, separate trial

For each application we drew the pilot from the Japanese agitation study, ARCH or ETHOS and evaluated predictions against everyone in trial 284, BRIDGE or TRIBUTE. The separate trial was excluded from model selection. The first row of results above averages over remaining participants from the same setting. Here each study has a new population, with changes in dose, comparator or event definition. Full calibration arms used 149/149, 2,040/2,014 and 2,144/2,125 people, respectively (active/comparator).

| Separate trial and outcome | Earlier rates only | Earlier rates + 25 per arm, fixed | Earlier rates + full calibration arms, fixed |
| --- | ---: | ---: | ---: |
| Trial 284, adverse-event study exits | 4.31 | 5.84 | 2.50 |
| BRIDGE, major cardiovascular events | 2.41 | 2.72 | 1.53 |
| TRIBUTE, reported pneumonia | 1.63 | 3.25 | 1.79 |

All errors are in percentage points. With the complete intermediate trial, the same rule improved two forecasts and worsened the third. These are three exploratory comparisons with uncertain true risks. [Separate-trial predictions and scores](separate_trials.csv) · [Observed arm counts and original sources](../treatment_forecasts/applications.csv)

### Agitation relief and stopping treatment

In the Japanese trial of brexpiprazole for agitation in Alzheimer’s dementia, 38/149 people assigned to 2 mg stopped for adverse effects, compared with 25/149 on placebo. Somnolence occurred in 24/149 versus 3/149. With 25 people sampled from the completed 2 mg arm, there was an 82.6% chance of seeing at least five stops. Four was the upper count predicted from the earlier trial. In the placebo arm there was also a 41.2% chance of exceeding its upper count of four. A high count in one arm alone cannot establish how much excess risk the drug caused. For the difference between arms, local rates first beat the earlier trial alone at 100 sampled per arm among the sizes tested. [Japanese trial](https://doi.org/10.1002/alz.14282) · [Prior trial and event definitions](../agitation_tolerability/README.md)

The Japanese trial reported separation from placebo on the agitation inventory at week 4 for 2 mg and week 8 for 1 mg. The multinational trial 213 reported separation for 2 mg at week 8. These are group-level visit comparisons. The flexible-dose trial 284 recorded adverse-event study exits in 9/133 versus 2/137 randomized participants, and its primary agitation estimate was −2.34 inventory points (95% CI −5.49 to +0.82). Tracking symptoms, somnolence and discontinuation over the same follow-up would better inform the trade-off for patients and caregivers. These results address agitation and tolerability. Memory preservation and everyday independence require their own outcomes. [Japanese trial](https://doi.org/10.1002/alz.14282) · [Multinational trial](https://doi.org/10.1001/jamaneurol.2023.3810) · [Trial 284](https://pubmed.ncbi.nlm.nih.gov/31708380/) · [Registry counts](https://clinicaltrials.gov/study/NCT01922258?tab=results)

## Reproduction and scope

We treated the published counts as fixed. For each arm we averaged over the exact distribution of event counts in a random sample without replacement, compared predictions with the unseen outcomes and tested the arm-level upper predictive limits. Enrollment times are unavailable. This measures how much a subset of completed outcomes could have informed the forecast. The data do not establish a prospective sample size or a safety stopping rule. The analysis rules were committed before scoring, after the published counts were known. [Protocol](PROTOCOL.md) · [Arm-level count checks](alerts.csv)

The underlying trial models use ParticleGAN 0.16.2 and the shared ALZ Unified v17 formulation. This analysis reuses the previously reproduced source fits. From the repository root, the following command checks all six tables against the committed inputs without network access. [Source panel, formulation and fit reproduction](../treatment_forecasts/README.md#reproduction) · [Released package](https://pypi.org/project/particlegan/0.16.2/)

```sh
python3 -B research/replication_priorities/local_outcomes/evaluate.py
```
