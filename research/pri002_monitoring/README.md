# What does a one-hour PRI-002 blood sample tell us?

**Keep the one-hour blood draw as a candidate screen for low later plasma exposure. The results give no basis for increasing a person’s dose or selecting them for expected memory benefit.** Of nine people given 300 mg daily, eight had complete week-four blood profiles. The three lowest one-hour measurements identified exactly the three lowest subsequent two-to-four-hour exposures. The direct ParticleGAN forecast found two. The one-hour measurement also identified all three lowest independent four-hour concentrations. [Frozen one-hour estimates](https://github.com/difflabai/alz-perturb-gan/commit/30440af3bd2234470a90475fd34d9b91c26867da) · [Phase 1b trial](https://doi.org/10.1038/s41467-025-59295-z)

The sponsor’s larger trial measured concentration **one hour** after dosing. Slide 10 labels the overlap between 300 mg and 600 mg plasma distributions as 90.8%, 90.7% and 83.6% at weeks 12, 24 and 48. These summaries cannot establish comparable exposure over the day or identify which person benefited. The larger trial missed its primary 48-week CDR-SB efficacy endpoint. [Sponsor presentation, slides 10–11](https://priavoid.com/wp-content/uploads/2026/11/20261117_Priavoid_CTAD-presentation-2026.pdf) · [Registry](https://clinicaltrials.gov/study/NCT06182085)

![The two source versions of one participant’s plasma curve and the low-exposure ranking under both versions](exposure_monitoring.png)

## Did the model improve the monitoring decision?

We trained on first-dose profiles from six other participants per fold. Forecasts used only the one-hour sample from the held person’s week-four profile. The reference used the later two- and four-hour concentrations, both excluded from the input. Each person contributed one reference observation. The trial was published before the analysis. We froze individual forecasts before using the later measured concentrations. [Protocol](PROTOCOL.md) · [Individual forecasts](forecasts.csv) · [Measured profiles](measured_profiles.csv)

| Method | Lowest three found, deposited data | Mean absolute late-exposure error, deposited | Error using the profile consistent with the published figure |
| --- | ---: | ---: | ---: |
| Measured one-hour concentration | 3 | Rank only | Rank only |
| First-dose late area carried forward | 2 | 4.45 | 6.33 |
| Log-linear ridge | 3 | **2.57** | 4.44 |
| Proportional regression | 3 | 4.19 | 2.41 |
| Training median area/concentration ratio | 3 | 6.04 | 4.17 |
| Training median area | 1 | 5.47 | 7.35 |
| Direct ParticleGAN | 2 | 3.58 | 5.46 |
| ParticleGAN scaled by measured concentration | 3 | 4.12 | **2.24** |
| Direct ParticleGAN with fallback to the training median ratio | 2 | 6.50 | 4.63 |

Errors are ng·h/mL. Using the published-figure reading, the scaled generator’s error was 7% lower than the best simple numerical model, below the required 20%. The three lowest participants stayed the same under both source readings. Direct measurement also recovered all three when any one participant was omitted and the remaining seven were reranked. At budgets two and four, direct measurement found one and four respectively. The direct generator missed participant 5 at the three-slot budget, whose observed late area was 3.23 ng·h/mL. Fresh draws returned the same three choices. None of the models earned an additional confirmed low-exposure case. [All budgets](triage.csv) · [Omit-one results](omit_one.csv) · [All checkpoints and full-area errors](errors.csv) · [Source sensitivity](source_sensitivity.csv)

Four of eight repeat-visit one-hour inputs fell within both the empirical training range and both final generators’ ranges. The fallback used the empirical ratio for the other four. In the earlier memory analysis, ten of 38 person–treatment profiles were inside both final seeds’ generated convex hulls, exactly the ten inside the respective empirical training hulls. **Zero of 19 people were supported under both treatments.** The failure to support individual treatment selection persisted even though the generators spanned some observed profiles. [Plasma coverage](coverage.csv) · [Memory coverage by patient, treatment, seed and checkpoint](recall_coverage.csv) · [Original recall test](../pri002_recall/README.md)

## One source discrepancy changes the comparison of sampling times

For participant 4, both source workbooks give 3.4 ng/mL at 30 minutes and 1.8 at two hours. The resulting four-hour area is 34.39 ng·h/mL. Supplementary Table S4 instead reports a 31.4 ng/mL peak at 30 minutes and an area of 70.89. Keeping the other three measured concentrations implies **16.80 ng/mL at two hours**. The published Figure 1 curve reads approximately 31.1 and 16.8 at these times. That version also reproduces both published time-point means and standard deviations and the group’s mean four-hour area. We retain the deposited values for the frozen primary score and report the second version as a sensitivity analysis. The original assay records would resolve the discrepancy. The supplemental workbook also labels the eighth profile as participant 6. The main figure workbook has unique IDs and independently matches each profile row. [Reported and recalculated areas](author_auc.csv) · [Digitized curve](published_curve.csv) · [Both source readings](source_sensitivity.csv) · [Published Figure 1](https://pmc-oa-opendata.s3.amazonaws.com/PMC12053642.1/41467_2025_59295_Fig1_HTML.jpg)

For predicting the four-hour concentration with a single test, the one-hour estimate had 2.03 ng/mL error and recovered all three low cases. The two-hour estimate had 2.10 ng/mL error and recovered two using the workbook. With the published-figure reading it had 1.00 ng/mL error and recovered all three. A later draw might improve numerical precision. Its advantage in this cohort rests on one disputed trajectory, and it identified no additional low participant. [Two-hour predictions frozen before the four-hour result](https://github.com/difflabai/alz-perturb-gan/commit/722027ec6af80f26069c92f8ffb42c96794800f8) · [Timing comparison](timing_comparison.csv)

## Did blood exposure identify memory benefit?

We matched all nine points in the paper’s Figure 3 to original measurements. Its horizontal coordinate agrees with the **first-dose peak** and its vertical coordinate with **log₂(day-28 / baseline CSF oligomers)**. Rank correlation was −0.70, with an exact two-sided permutation p of 0.043. Using absolute oligomer change instead gave −0.43 (p = 0.250). Replacing first-dose peak with week-four late exposure gave −0.21 against log-ratio change in eight people, or −0.24 under the alternative source reading. Oligomers fell in three of nine treated and two of ten placebo recipients. Only three treated participants had quantifiable week-four CSF drug concentrations, and the authors identified loss to the storage vials. [Figure 3 pairs](figure3_pairs.csv) · [Correlations](clinical_correlations.csv) · [Oligomer counts](oligomer_changes.csv) · [Supplementary Table 7](https://pmc-oa-opendata.s3.amazonaws.com/PMC12053642.1/41467_2025_59295_MOESM1_ESM.pdf)

Among the eight with repeat blood measurements, late exposure had rank correlations of +0.40 with day-56 word-list delayed-recall change and +0.19 with WMS delayed-recall change (+0.44 and +0.29 with the alternative curve). These were exploratory, within-treatment comparisons. On WMS delayed recall, all nine active participants averaged a five-point gain and ten placebo participants averaged 3.7. The randomized difference was **+1.3 points** (95% Welch interval −4.5 to +7.1). A clinical exposure target would need independent evidence on tolerated exposure, memory and everyday function. [Individual observations](clinical_observations.csv) · [Randomized comparison](memory_contrast.csv)

## Reproduce

The original authors’ source files are downloaded and checked by SHA-256. All 12 exposure fits use the same ALZ formulation and the verified ParticleGAN 0.16.2 release, with two settings and two seeds. The commands verify the stored arrays, forecasts and result tables, restore the models, and sample both matching and fresh draws. Run from the repository root in a Python 3.11 environment. [Shared formulation](../replication_priorities/inputs/formulation.json) · [Frozen model archives](weights)

```sh
cd research/pri002_monitoring
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cache_dir=/tmp/pri002-monitoring
python -B fit_pk.py "$cache_dir" --jobs 6
python -B predict_pk.py "$cache_dir"
python -B memory_support.py "$cache_dir"
python -B timing.py hour1 "$cache_dir"
python -B timing.py hour2 "$cache_dir"
python -B score_pk.py "$cache_dir"
python -B timing.py score "$cache_dir"
python -B clinical.py "$cache_dir"
python -B reconcile.py "$cache_dir"
python -B figure.py "$cache_dir"
```
