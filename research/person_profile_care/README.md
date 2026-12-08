# Do monthly nurse-led care-planning meetings improve quality of life in dementia care homes?

A Swiss trial randomized 23 care homes to start monthly meetings at three, six or nine months. Staff already assessed residents' symptoms monthly in all homes. At the meetings a nurse helped staff and participating family members use those assessments to plan care for individual residents. The decision is whether to add the meetings to structured assessment. Accounting for when homes started the meetings leaves their added benefit uncertain. The trial measured staff-rated quality of life on the 0–100 QUALIDEM scale, with higher scores indicating better quality of life. [Trial report](https://pubmed.ncbi.nlm.nih.gov/39542035/) · [Trial protocol](https://doi.org/10.1111/jan.14953)

## What happened to residents?

At six months the 17 rated residents in early-start homes had all received the program, and the 66 rated residents in late-start homes were still under usual care plus assessment. Coverage differed substantially. The early group had ratings for 17/36 baseline residents (47%) in four of five homes. The late group had ratings for 66/82 (80%) in all eight homes. One additional rating in the wider window brought the fifth early home back into the comparison. Each home has equal weight. [Coverage and exposure by home](coverage.csv)

| Six-month comparison | Early minus late, points | 95% interval |
| --- | ---: | ---: |
| Observed quality of life (72.87 vs 68.05) | +4.82 | −8.94 to +18.59 |
| Change from baseline (+3.49 vs +0.27) | +3.22 | −5.26 to +11.69 |
| Adjusted for real-only ridge forecast | +3.94 | −4.89 to +12.77 |
| Adjusted for primary ParticleGAN forecast | +3.90 | −5.07 to +12.88 |
| Change from baseline, wider window | +1.78 | −5.96 to +9.52 |

The observed difference in change remained positive when each available home was omitted in turn (+0.49 to +4.91). In the wider window omitting one home gave differences from −0.63 to +3.47. These intervals and sensitivity checks describe residents with ratings. Of the 19 missing early ratings, 18 residents had a death recorded; all 16 missing late ratings were in residents with a death recorded. The file gives no death dates. Assigning every missing score the extremes of the scale yields arithmetic bounds of −39.28 to +32.78 points across all 13 homes. A score after death is undefined, so these bounds only illustrate how much information is missing. [Both windows and leave-one-home-out estimates](effects.csv) · [Bounds](bounds.csv)

## How much does study time matter?

The authors reported +2.60 points (95% CI +1.34 to +3.85) in a model using all available ratings with a treatment indicator and resident and home random intercepts. Their model adding days in the study estimated +0.89 (−1.39 to +3.18). We compared mean scores within homes at matched three-month study visits. As more time passes, more homes have started the intervention. A home-only analysis counts some change over time toward the intervention. [Published results](https://pubmed.ncbi.nlm.nih.gov/39542035/) · [Authors' data and model code](https://doi.org/10.5281/zenodo.4008427)

| Our rollout comparison | Estimated points | 95% interval |
| --- | ---: | ---: |
| Scheduled exposure, adjusting for home | +3.38 | +0.001 to +6.76 |
| Scheduled exposure, adjusting for home and study period | −1.33 | −5.71 to +3.05 |
| Recorded time exposed, adjusting for home and study period | −2.49 | −8.44 to +3.45 |
| Scheduled exposure, only periods with contemporaneous controls | +2.13 | −6.30 to +10.56 |

There were 979 resident visits across 127 observed home-periods. The first period included 232 residents in 23 homes, the last 110 in 19. The scheduled measure compares a full prior quarter under the program with a quarter under assessment alone. The observed measure uses the fraction of that quarter exposed. The six- and nine-month periods had homes on both schedules, giving 43 home-periods in 22 homes. The analyses weight home-periods equally and cluster errors by home. All use the protocol's t reference with 22 degrees of freedom. The observed-dose measure describes time since introduction. It does not count meetings attended by a particular resident or family. [Home-period data](home_periods.csv) · [Rollout estimates](rollout.csv)

## Did the model help?

We used the ten middle-sequence homes for development. Nine contributed the 80 residents with complete baseline and six-month pairs; 71 of those 80 six-month visits occurred after crossover. From baseline total, age, care relationship and social relations, we predicted the follow-up score under that mixed schedule. All 118 baseline residents in the 13 reserved early and late homes had complete predictors. We froze their forecasts before opening follow-up scores. The model predicts prognosis. Randomized start time supplies the treatment comparison. [Protocol commit](https://github.com/difflabai/alz-perturb-gan/commit/5c72e19801d7cdd7e267b854ec0aa1444c983009) · [Forecast commit](https://github.com/difflabai/alz-perturb-gan/commit/1e176fc2a485188472e000592b9777819f545d12)

| Prognostic adjustment | Error in late-start controls (RMSE, points) | Width of six-month contrast interval |
| --- | ---: | ---: |
| Development mean | 12.20 | 27.53 |
| Resident's baseline score | 13.84 | 16.95 |
| Ridge on real residents | **10.13** | 17.67 |
| Ridge on real and ParticleGAN rows, 3,000 updates | 10.38 | 17.94 |
| Same saved generator, fresh draws | 10.38 | 17.94 |

Real-only ridge had the lowest error on the 66 late-start residents with measured outcomes. Baseline change gave the narrowest interval among the methods in the table. The primary generator missed both requirements for adoption. The 750- and 1,500-update errors were 10.18 and 10.49. Both reference settings produced identical saved arrays within each seed in this fit. Generated rows supplied half of the ridge training weight and added no residents or homes. [All forecast errors](accuracy.csv) · [Predictions](forecasts.csv) · [Treatment estimates](effects.csv)

## What would change the care decision?

The trial delivered 401 discussions, showing that homes can run the program. The data leave open whether residents experience a worthwhile benefit from adding it. Staff knew when meetings started and supplied the ratings. The trial enrolled people with dementia of various causes. It reported quality of life and symptoms, with no validated meaningful-difference threshold for QUALIDEM and no treatment comparison on memory, everyday independence or harms. An independent comparison with assessors unaware of assignment, better follow-up and a prespecified way to account for deaths would help decide whether the extra staff and family time improves residents' lives. [Trial and limitations](https://pubmed.ncbi.nlm.nih.gov/39542035/)

## Reproduction

The source is the observed QUALIDEM CSV deposited by Spichiger and colleagues under CC BY 4.0. The data reader verifies the archive checksum and restricts which rows are read during training and prediction. The training command verifies the current PyPI wheel and installed Python sources. All four fits use the ALZ Unified v17 formulation, ParticleGAN 0.16.2, both settings and seeds 22 and 251. The commands below re-download the source if needed, refit and compare all saved arrays, restore both generators per setting, and verify all forecasts and results. [Data and license](https://doi.org/10.5281/zenodo.4008427) · [ALZ formulation](../replication_priorities/inputs/formulation.json) · [ParticleGAN release](https://pypi.org/project/particlegan/0.16.2/)

```sh
python -m pip install -r research/person_profile_care/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B research/person_profile_care/fit.py /tmp/person-profile-care --jobs 4
python -B research/person_profile_care/predict.py /tmp/person-profile-care
python -B research/person_profile_care/evaluate.py /tmp/person-profile-care
```
