# Does sertraline relieve depression in people with Alzheimer’s disease?

In HTA-SADD, the 13-week mood score favored usual care plus placebo by 1.17 Cornell points. The interval excluded a two-point average benefit from adding sertraline. By week 39, **46/107** people assigned sertraline and **29/111** assigned placebo had an adverse reaction.

## What the trials measured

The single-center DIADS trial enrolled 44 outpatients with Alzheimer’s disease and major depression. Its week-12 mean Cornell Scale for Depression in Dementia scores were 10.3 on sertraline and 14.9 on placebo, a 4.6-point advantage. The groups had started at 20.2 and 18.1, respectively, and the trial carried the last score forward when a subsequent score was missing. The forecast uses the unadjusted endpoint means and their standard errors. The investigators’ longitudinal analysis also favored sertraline. They did not find a significant cognitive advantage. [DIADS, methods and Table 3](https://jamanetwork.com/journals/jamapsychiatry/fullarticle/207604)

HTA-SADD tested sertraline with a target dose of 150 mg/day against placebo, both with usual care. Participants had probable or possible Alzheimer’s disease, at least four weeks of depression and a baseline Cornell score of at least eight. The baseline-adjusted benefit was **−1.17 Cornell points (95% CI −2.58 to +0.23)**, where positive values favor sertraline. That interval still allows two points of average worsening. Adverse reactions were 16.9 percentage points more frequent with sertraline (unadjusted 95% CI +4.2 to +28.8). Five participants in each group died by 39 weeks. The trial excluded people at critical risk, including suicide risk. In a separate 131-person trial, DIADS-2, the ordinal global mood response at 12 weeks also showed little difference (OR 1.01, 95% CI 0.52–1.97). These results weigh against routine first-line sertraline for depression as defined in HTA-SADD. [HTA-SADD trial](https://pubmed.ncbi.nlm.nih.gov/21764118/) · [DIADS-2 trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC2842121/) · [Absolute contrasts](clinical.csv)

At week 13 the unadjusted scores averaged 8.6 in 78/107 sertraline recipients and 7.8 in 95/111 controls, in the same direction as the adjusted comparison. If the missing placebo scores averaged 7.8, assigning every missing sertraline participant the best possible score of zero would give at most 1.53 points of average benefit. If missing scores in both arms vary freely across the scale, the range is −9.89 to +5.88 points. These are crude scenarios calculated from rounded arm means. They make explicit how much depends on the 45 missing scores. [HTA-SADD Table 3](https://discovery.ucl.ac.uk/id/eprint/1321798/1/HTA-SADD%20clean%20accepted%20lancet.pdf#page=24) · [Missing-score scenarios](sensitivity.csv)

## How well did the pilot predict the next trial?

The primary model forecast 2.59 Cornell points of benefit. Its interval included the observed −1.17, but also allowed a much larger benefit than the later trial did. The no-effect forecast missed by 1.17 points, compared with 3.76 for ParticleGAN.

All entries below are in Cornell points. Positive estimates favor treatment. The 80% range predicts the later trial estimate. A lower interval score rewards a narrower range and penalizes missing the observation.

| Method | Forecast | 80% range | Absolute error | Interval score |
| --- | ---: | ---: | ---: | ---: |
| No effect | 0.00 | -5.52 to 5.52 | 1.17 | 11.03 |
| Repeat pilot effect | 4.60 | -0.99 to 10.19 | 5.77 | 13.00 |
| Half the pilot effect | 2.30 | -3.09 to 7.69 | 3.47 | 10.78 |
| Linear regression | 3.53 | -5.01 to 12.06 | 4.70 | 17.07 |
| Observed-data kernel | 3.07 | -1.23 to 7.37 | 4.24 | 8.60 |
| ParticleGAN primary | 2.59 | -2.45 to 7.63 | 3.76 | 10.08 |
| ParticleGAN challenger | 2.59 | -2.45 to 7.63 | 3.76 | 10.08 |
| ParticleGAN with range check | 2.59 | -3.00 to 8.18 | 3.76 | 11.18 |

The model used four existing ParticleGAN 0.16.2 checkpoints from the ALZ Unified v17 training workflow, with two settings and seeds 22 and 251. Eight drug programs from the other two disease areas supplied the training examples. Four historical drug programs in this disease supplied the calibration errors. The largest absolute error sets the 80% range. Four programs cannot support a finite 90% range by the same rank calculation. The nominal percentage assumes the new program and calibration programs have comparable error distributions. The intervals cover estimates in other trials, which include sampling error. They do not describe variation in individual treatment benefit. [Training and calibration design](PROTOCOL.md) · [Four calibration programs](calibration.csv) · [Frozen forecasts](https://github.com/difflabai/alz-perturb-gan/commit/2170ca7649f44c17909d87c9cd67386d6998f28a)

We also applied the widths to the earlier vitamin D and donepezil in severe Alzheimer’s disease validation results. The summary gives each program equal weight and averages multiple cohorts within a program first. These three programs per disease provide a retrospective check on calibration. They cannot establish a reliable long-run coverage rate. Neither ParticleGAN setting beat every simple method on both point error and interval score for the new trial. [All external estimates](external_checks.csv) · [Program-weighted summary](external_summary.csv) · [Clinical decision thresholds](decisions.csv)

## Reproduce

From the repository root, run the following commands. The forecast reads calibration outcomes from earlier programs. It runs without the new trial outcome file.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B research/replication_intervals/forecast.py
python -B research/replication_intervals/evaluate.py
python -B research/replication_intervals/sensitivity.py
python -B research/verify_formulation.py --check-pypi
```
