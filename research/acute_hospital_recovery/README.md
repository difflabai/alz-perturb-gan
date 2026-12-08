# Cognitive improvement and independent transfers after acute hospital care

**43 of 115 people who improved by at least three Mini-Mental State Examination (MMSE) points still needed help getting between bed and chair at 90 days.** All 115 had a recorded transfer assessment. Among the 80 who had needed transfer help at admission and improved cognitively, 43 regained independent transfers and 37 still needed assistance. Among the 35 cognitive improvers who had transferred independently at admission, six needed help at follow-up. A repeat cognitive score alone would miss a practical need for assistance. [Patient-level cross-tabulations](cognition_and_assistance.csv)

The TEAM randomized trial compared a specialist medical and mental health unit with usual geriatric or general medical care at one English hospital. It enrolled older adults admitted with acute confusion, including people with dementia, delirium or both. The public release contains 599 of 600 recruits. The analysis concerns function after acute illness. The study cannot establish recovery from Alzheimer’s disease. [Trial](https://doi.org/10.1136/bmj.f4132) · [Public individual records and codebook](https://doi.org/10.5061/dryad.90p17) · [Economic evaluation](https://doi.org/10.1371/journal.pone.0140662)

## What difference did specialist hospital care make?

| 90-day outcome | Specialist unit | Usual care |
| --- | ---: | ---: |
| Participants in the release | 309 | 290 |
| Died | 68 | 71 |
| Alive, transfer unrecorded | 53 | 35 |
| Needed transfer assistance | 92 | 85 |
| Transferred independently | 96 | 99 |
| Regained independence among those needing help at admission | 47/210 | 55/213 |
| Walked independently on level ground, allowing an aid | 117 | 106 |

Standardizing both wards to the same distribution of prior care-home residence gave 31.7% versus 33.5% alive and documented as transferring independently, a **−1.7 percentage point** difference for the specialist unit (95% participant-bootstrap interval −9.3 to +5.7). Allowing every living person with an unrecorded transfer to be independent in one arm and dependent in the other gives a range of −13.7 to +15.9 points for the underlying difference. Randomization preceded recruitment, and the arms differed in prior residence. Admission abilities were measured after assignment. The subgroup recovery counts above describe the observed course. [Full denominators](ward_outcomes.csv) · [Standardized contrast and missing-outcome bounds](ward_difference.csv)

The investigators observed more time spent engaged or in a positive mood in the specialist unit (79% versus 68%) and greater family satisfaction (91% versus 83%). Days at home were uncertain, with medians of 51 and 45 days and a difference interval from −12 to +24 days. The individual days-at-home endpoint is absent from this release. In the records reviewed for falls, 30/110 specialist-unit patients and 17/95 usual-care patients had a documented inpatient fall. The difference interval included zero (−2 to +20 percentage points). The clearest benefit of this ward model was its effect on the experience of care. [Published trial outcomes](https://doi.org/10.1136/bmj.f4132)

## Could a model prioritize direct checks?

At cognitive reassessment, 328 survivors had an admission transfer score, age and paired MMSE values. Of these, 150 needed transfer help, 177 were independent and one had no follow-up transfer score. We froze scores for all 328, giving early checks to half in each ward. The ward group supplying the model's training records was always different from the group supplying its test records. This tests a research scenario with 164 early checks. The trial did not assign care based on forecasts. [Analysis plan](PROTOCOL.md) · [Frozen forecasts and weights](https://github.com/difflabai/alz-perturb-gan/commit/724bf566d81bb4cb2871b687ae3f25f573acb8cc)

| Priority for the 164 checks | Known people needing help reached, of 150 |
| --- | ---: |
| Logistic regression with cognitive change | 99 |
| Lower follow-up MMSE | 96.8 |
| Worse admission transfer score | 94.6 |
| Logistic regression with admission information | 94.5 |
| ParticleGAN, frozen final model | 91 |
| Ten nearest measured participants | 90.9 |
| Smaller cognitive gain | 87.4 |
| Lottery | 75 |

Ties share slots. ParticleGAN reached 16 more than a lottery (95% paired bootstrap interval +7.5 to +25.5) and eight fewer than full regression (−18 to +1). It reached 44/76 known cases on the specialist unit and 47/74 in usual care. Both fall below the prespecified 90% sensitivity criterion for omitting later checks. Checking everyone with paired cognition would include all 150 observed cases. Of another 132 survivors without paired MMSE, 45 had a transfer assessment and 27 needed assistance. Their need would be invisible to a workflow requiring two cognitive scores. [All comparisons](priority_comparisons.csv) · [Each ward and checkpoint](priority_results.csv)

![Transfer outcomes among cognitive improvers and the yield of 164 early direct checks.](transfer_checks.png)

The three-point definition reproduces the investigators' reported counts of 52 specialist and 63 usual-care improvers. Even among people gaining five or more points, 29/81 needed help. For a two-point gain the count was 52/136. The workbook records a follow-up MMSE total of zero for all 139 deaths. We exclude those values from cognitive change and retain deaths in the full ward comparison. Every survivor with a recorded cognitive total had 11 scored follow-up items that summed to that total. Complete 10-item Barthel scores in the public file averaged 11.51 and 11.60 (185 and 183 participants) versus 11.6 in both groups in the published analysis (187 and 184). The transfer item has wider coverage. [Source checks](source_audit.csv) · [Thresholds and missing assessments](cognition_and_assistance.csv)

## Reproduce

The input workbook and codebook are fetched from the public archive and checked by SHA-256. The shared fitter checks the installed source against the current PyPI wheel. Eight fits used released ParticleGAN 0.16.2 with the exact ALZ Unified v17 settings, 3,000 updates, two seeds and two settings in each training ward. The two settings produced identical archives at matched ward and seed, giving four distinct fits. An independent download and refit reproduced every saved array. Restored models reproduced all final draws and forecasts. Changing the draw seed moved 2.5 specialist and three usual-care slots after sharing ties. The paired intervals resample people within test ward and reallocate the fixed capacity. They condition on the fitted models and this one hospital. [Shared formulation](../replication_priorities/inputs/formulation.json) · [Restoration results](redraw.csv) · [PyPI release](https://pypi.org/project/particlegan/0.16.2/)

Use Python 3.11 with the [study requirements](requirements.txt). Run from this directory. Commands verify the committed outputs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
team_cache=/tmp/team-acute-hospital
python -B fit_team.py "$team_cache" --jobs 4
python -B forecast_team.py "$team_cache"
python -B evaluate_team.py "$team_cache"
python -B replay_team.py "$team_cache"
python -B figure.py
```
