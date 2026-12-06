# How much cognitive benefit carries across structured lifestyle programs?

In people at elevated risk of cognitive decline, two years of structured exercise, diet, cognitive and social activity, and vascular risk monitoring produced a modest advantage on cognitive testing. The incremental benefit depends on the program and what the control group receives. The outcomes most relevant to continuing a demanding program are sustained everyday function, adverse effects and dementia incidence.

In FINGER, 1,260 adults in Finland were randomized to a multidomain program or general health advice. The annual difference on its global cognitive composite was 0.022 SD (95% CI 0.002 to 0.042). Musculoskeletal pain was reported by 32 intervention participants and zero controls. A secondary study found 1.20 points less worsening on the ADL disability scale at two years (95% CI 0.38 to 2.02 points less). The population had relatively good function at entry, and the patient importance of that difference remains uncertain. [FINGER cognition and safety](https://pubmed.ncbi.nlm.nih.gov/25771249/) · [Daily function](https://doi.org/10.1111/jgs.15837)

US POINTER randomized 2,111 at-risk adults. Both groups received lifestyle advice. The structured program involved 38 team meetings over two years compared with six under self-guidance. The adjusted difference in annual cognitive change was 0.029 SD (95% CI 0.008 to 0.050). Both groups’ scores improved, and repeated testing can affect these scores. Serious adverse events affected about 12% and 14%, respectively. This contrast measures the extra benefit of structured delivery. These cognitive results alone leave dementia incidence and the duration of independent living unresolved. [US POINTER randomized trial](https://doi.org/10.1001/jama.2025.12923)

Delivery mattered in two additional settings. In LatAm-FINGERS, 1,065 adults across 11 countries received a structured or flexible program. The annual advantage was 0.11 SD (95% CI 0.06 to 0.15), outside every model's central 80% interval using FINGER as index. Musculoskeletal symptoms were reported in 21% versus 2%, and dropout was 15.2% versus 20.2%. We added this as an exploratory check after selecting the primary pair. It shares the Finnish index estimate. In Germany’s cluster-randomized AgeWell.de primary-care study, 819 of 1,030 completed 24 months. The adjusted difference in global cognition at follow-up was 0.010 (95% CI −0.113 to 0.133). This endpoint used a follow-up contrast on its own composite, so we kept it outside the annual-slope forecast. [LatAm-FINGERS](https://pubmed.ncbi.nlm.nih.gov/42442374/) · [AgeWell.de](https://pmc.ncbi.nlm.nih.gov/articles/PMC10917033/)

## Can the effect in a second trial be forecast?

Eight drug programs in the other two diseases supplied the training data. Four programs in this disease and the primary clinical comparison were held out. Each trial pair contributed one observed difference in treatment effect, scaled by the uncertainty of the two estimates. The model learned a single distribution of those differences, with one common condition. It had no patient features, dose or regimen inputs. The reference forecast carries forward the index trial effect and adds independent sampling uncertainty. This benchmark assumes approximate normality and independence of the estimates within a pair. Selective trial reporting, different patient populations and endpoint definitions limit transportability. The target trial’s reported precision is used retrospectively.

The table scores the entire predictive distribution with the continuous ranked probability score (CRPS). Lower scores and lower absolute median errors are better. Both are expressed in units of the combined standard error. No model was chosen using the target disease. The primary ParticleGAN failed the prespecified promotion rule on both the four-program average and the named clinical comparison. Four historical comparisons are too few to establish a general ranking. [Prespecified methods](PROTOCOL.md) · [Scores by trial, 80% intervals and coverage](scores.csv) · [Promotion decision](decision.csv)

| Forecast | Mean CRPS, four programs | CRPS, US POINTER | Absolute median error, US POINTER |
| --- | ---: | ---: | ---: |
| Unchanged effect | 0.661 | 0.321 | 0.473 |
| Empirical distribution | 0.948 | 0.553 | 1.030 |
| Predictive Student t | 0.908 | 0.590 | 0.963 |
| ParticleGAN primary | 0.967 | 0.590 | 1.063 |
| ParticleGAN challenger | 0.941 | 0.560 | 0.944 |

For US POINTER, the primary model forecast an annual advantage of 0.013 SD (central 80% interval −0.005 to 0.027). The observed advantage of 0.029 SD was just above it. Carrying forward the Finnish estimate gave 0.022 SD.

## Reproduce the comparison

From the repository root, use the treatment study environment. To refit, run `python research/confirmation_drift/train.py fit VARIANT SEED` for each of `primary` and `challenger` and both seeds (22 and 251). Then run the two commands below. The repository-wide replay checks both against the recorded outputs.

```sh
python research/confirmation_drift/train.py freeze
python research/confirmation_drift/score.py
```

The installed ParticleGAN sources, original ALZ Unified v17 formulation and saved weights can be checked with `python research/verify_formulation.py --check-pypi`. Development data and held-out effect estimates are available as trial-level rows. [Development pairs](development.csv) · [Historical panel sources and file hashes](panel_sources.json) · [Clinical trial inputs and citations](clinical_trials.csv)
