# Did the trial forecasts anticipate MRI-detected edema during routine lecanemab care?

In a separate Mass General Brigham cohort, 57 of 468 lecanemab recipients developed MRI-detected amyloid-related edema or effusion (ARIA-E) during observed follow-up. Applying the archived primary ParticleGAN probabilities to those patients predicted 7.9 cases. Applying the CLARITY AD treated-arm frequencies by APOE ε4 copy number predicted 53.4. The model substantially underestimated harm in this cohort. Its zero risk predictions in the first two groups are unsuitable for decisions about MRI surveillance. [Clinic cohort, Table 2](https://doi.org/10.1093/brain/awag267) · [CLARITY trial safety analysis, corrected Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC11234521/)

| APOE ε4 copies | Clinic patients | Detected ARIA-E | Symptomatic ARIA-E | CLARITY treated-arm forecast | ParticleGAN forecast |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 172 | 15 (8.7%) | 5 (2.9%) | 5.4% | 0.0% |
| 1 | 241 | 29 (12.0%) | 10 (4.1%) | 10.9% | 0.0% |
| 2 | 55 | 13 (23.6%) | 3 (5.5%) | 32.6% | 14.3% |

Each person contributes one outcome. Symptomatic events are included in the ARIA-E column. The forecasts target any ARIA-E. With lower Brier scores indicating better risk predictions, the direct genotype-specific frequencies scored 0.1064, the pooled trial frequency 0.1070, and ParticleGAN 0.1162. The paired primary-model minus genotype-frequency difference was +0.0098 (approximate 95% CI +0.0030 to +0.0167). The direct genotype score’s AUC was 0.592. Genotype helped describe group risks, with limited ability to distinguish individual cases. [Group calibration](by_genotype.csv) · [All five frozen forecasts and scores](scores.csv)

The clinic required prior MRI screening and used stricter microhemorrhage exclusions for ε4 homozygotes. The analysis required at least 90 days of follow-up and surveillance imaging. Patients received an average of 21 infusions (range 1–48), whereas the CLARITY inputs summarized 18 months. This score measures detected events over the clinic’s available observation period. Individual event and censoring times would be needed to assess absolute risk at a common horizon. A pooled probability of 12.6% happened to give 58.9 expected cases overall, yet it forecast the same risk across all three groups. [Clinic methods and follow-up](https://doi.org/10.1093/brain/awag267)

The saved probabilities came from four ParticleGAN 0.16.2 ALZ Unified v17 fits using only the six CLARITY genotype-by-arm counts. The code keeps the two ε2/ε4 events in the one-copy group. The paired intervals condition on the source predictions and use the sample variance of individual loss differences from the published counts. The additional source baseline labelled `no_effect` pools placebo and active arms within genotype. [Exact source commit, fits and replay code](https://github.com/difflabai/alz-perturb-gan/tree/9730b16b14f5297135b87036c46fc07e3fd7f26f/research/subgroup_transfer) · [Source forecasts](trial_forecasts.csv) · [Clinic counts](clinic.csv)

## Reproduce

From the repository root, the following command regenerates the comparisons in memory and checks them against the saved tables. The analysis reuses the frozen ParticleGAN 0.16.2 forecasts with the shared ALZ Unified v17 formulation.

```sh
python3 research/replication_priorities/external/evaluate.py --check
```
