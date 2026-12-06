# How does gradual donanemab titration affect the risk of brain edema?

In amyloid-positive early symptomatic Alzheimer’s disease, the randomized TRAILBLAZER-ALZ 6 trial compared two monthly donanemab schedules. One began with 350, 700 and 1,050 mg. The original schedule began with three 700 mg infusions. Both delivered the same cumulative dose by infusion three and continued at 1,400 mg. By week 76, edema or sulcal effusion on MRI (ARIA-E) had been recorded in **33/212 (15.6%) versus 50/207 (24.2%)**, or 86 fewer affected people per 1,000 with gradual titration (unadjusted 95% interval 9 to 162 fewer). The FDA prescribing information uses the gradual schedule and calls for a baseline MRI and MRIs before the second, third, fourth and seventh infusions. [Randomized dose comparison](https://doi.org/10.1016/j.tjpad.2025.100266) · [FDA prescribing information](https://www.accessdata.fda.gov/drugsatfda_docs/label/2025/761248s004lbl.pdf)

Most first ARIA-E events occurred early. By week 24 the trial had recorded 29 versus 49 affected participants. Four more in the gradual group and one in the original group had a first recorded event by week 52. The counts were unchanged at week 76. Symptomatic ARIA-E occurred in 6/212 versus 10/207 (20 fewer per 1,000, 95% interval 61 fewer to 19 more). There were zero versus four radiographically severe ARIA-E cases, two versus one macrohemorrhages and 17 versus 16 treatment discontinuations due to adverse events. Among APOE ε4 homozygotes, 5/21 versus 12/21 developed ARIA-E. Those subgroup counts give limited precision. [Week 24 report](https://doi.org/10.1002/alz.70062) · [Week 76 safety and subgroup counts](clinical_counts.csv) · [Intervals and timing](clinical.json)

The adjusted mean amyloid PET change at week 76 was −70.9 versus −72.1 Centiloids. The trial measured safety and amyloid removal. It did not assess changes in cognition or daily function, so comparable preservation of memory or independence under the two schedules remains unverified. [Week 76 report](https://doi.org/10.1016/j.tjpad.2025.100266)

## How accurately did the model predict later events?

The primary model estimated the same week-24 source risk in both arms (18.4% averaged over seeds). Extending that risk through week 76 overpredicted newly recorded ARIA-E in both groups. Carrying the week-24 counts forward was much closer. Differences in cumulative model forecasts between arms arise from the observed week-24 counts.

| Evaluation | Arm | Recorded events in scored interval | Primary | Challenger | Empirical constant rate | Carry-forward |
|---|---|---:|---:|---:|---:|---:|
| week76 | modified | 4/183 (2.2%) | 35.6% | 34.2% | 27.3% | 0.0% |
| week76 | standard | 1/158 (0.6%) | 35.6% | 34.2% | 44.3% | 0.0% |
| week52 | modified | 4/183 (2.2%) | 21.1% | 20.2% | 15.8% | 0.0% |
| week52 | standard | 1/158 (0.6%) | 21.1% | 20.2% | 27.0% | 0.0% |

For a later report in the same cohort, the score counts only newly recorded events among those with no event previously recorded. These aggregate denominators do not adjust for censoring or prove continuous observation. Weeks 52 and 76 describe the same participants. The conditional generator used one source trial, two arms and no participant-level covariates. It gave identical binary event frequencies in both arms at each seed. [Forecasts by seed](seed_risks.csv) · [Evaluation counts](evaluation.csv)

Against the empirical constant-rate forecast, the primary model’s difference in equal-arm Brier loss was -0.00973 (95% bound -0.01349 to -0.00542). Against carry-forward it was +0.11688 (95% bound +0.09125 to +0.12517). Lower is better. The prespecified rule required the upper paired bound to be below zero for both comparisons. The model did not pass. The bounds treat the forecasts as fixed. [All six forecasts and scores](metrics.csv) · [Paired comparisons](comparisons.csv) · [Frozen protocol](PROTOCOL.md)

## Reproduce

The four new fits use released ParticleGAN 0.16.2 with the same ALZ `unified_v17` formulation, primary and challenger settings, and seeds 22 and 251. Each fit ran 3,000 updates. The event probability is the fraction of 4,096 draws above zero per arm and seed. Synthetic draws add no trial participants. The target reports were public when this retrospective protocol was written. [Exact formulation](../patient_outcomes/formulation.json) · [ParticleGAN 0.16.2](https://pypi.org/project/particlegan/0.16.2/)

From the repository root, the integrated replay loads the fitted weights and checks all seven new outputs. To refit one model, run `python research/treatment_timing/train.py fit primary 22` in a separate checkout.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
python -B research/replay_treatment.py
```
