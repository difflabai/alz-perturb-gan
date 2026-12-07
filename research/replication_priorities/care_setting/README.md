# Does a second memory clinic confirm the lecanemab edema forecasts?

Washington University observed MRI-detected edema or effusion (ARIA-E) in **29 of 192 lecanemab recipients with known APOE ε4 status**. The original ParticleGAN forecast predicted 2.3 cases and its source-calibrated version predicted 14.8. The direct CLARITY trial frequencies by genotype predicted 20.3. Applying the frequencies from Mass General Brigham predicted 22.5. The St Louis cohort was published before the Boston cohort. This comparison tests transfer between sites retrospectively. [St Louis, Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC12070285/) · [Boston, Table 2](https://doi.org/10.1093/brain/awag267) · [Model and reference scores](scores.csv)

| APOE ε4 copies | St Louis patients with ARIA-E | St Louis observed | Boston observed | CLARITY forecast | Calibrated model |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 8/74 | 10.8% | 8.7% | 5.4% | 3.5% |
| 1 | 15/102 | 14.7% | 12.0% | 10.9% | 4.0% |
| 2 | 6/16 | 37.5% | 23.6% | 32.6% | 51.1% |

The calibrated model underestimated edema in the two larger groups and overestimated it in the smallest group at both sites. In St Louis the Brier scores were 0.12545 for CLARITY, 0.12548 for Boston, 0.13305 for the calibrated model and 0.14380 for the original model. Lower scores indicate better patient-level probability estimates. The paired difference from CLARITY was +0.01835 (approximate 95% CI +0.00708 to +0.02962) for the original model and +0.00761 (−0.00137 to +0.01658) for the calibrated model. These intervals condition on the source forecasts. The data give little reason to prefer one empirical reference over the other. [St Louis counts](observed.csv) · [Boston counts](../external/clinic.csv) · [Frozen predictions](../risk_readout/forecasts.csv)

Of 234 people who started lecanemab in St Louis, 194 received at least four infusions and had a monitoring MRI. Two had unknown genotype and neither had ARIA-E. Mean treatment duration was 6.5 months. Boston required at least 90 days of treatment and one surveillance MRI. CLARITY reported 18 months. The comparison measures events detected over those observation periods. In St Louis 11/194 developed symptomatic ARIA, including two with severe symptoms. The clinic reported symptomatic ARIA in 8/30 with mild dementia versus 3/164 with very mild dementia or mild cognitive impairment. The small counts and different endpoints limit individualized risk estimates. These results do not support using the generator to relax monitoring. [St Louis, methods and symptomatic outcomes](https://pmc.ncbi.nlm.nih.gov/articles/PMC12070285/) · [Boston report](https://doi.org/10.1093/brain/awag267)

Run `python3 research/replication_priorities/care_setting/evaluate.py` from the repository root to verify the table of scores. The analysis uses the saved ParticleGAN 0.16.2 ALZ Unified v17 forecasts. [Design](PROTOCOL.md) · [Source fits and release check](../risk_readout/README.md)
