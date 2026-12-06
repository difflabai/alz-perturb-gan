# Does a baseline daily-function forecast sharpen the exercise trial result?

In a randomized pilot involving 30 people with Alzheimer’s disease, 8/12 assessed after home exercise and 1/14 after usual care maintained or improved their daily-function score at week 24. The difference was **59.5 percentage points** (95% CI 22.7 to 79.9). Three people assigned exercise and one assigned usual care lacked this measurement. Across all 30, assigning every missing outcome either way gives a sample difference of +40.0 to +66.7 points. Maintaining the score is an operational threshold. It can turn on one point. The trial measured daily function 12 weeks after the exercise program ended. [Holthoff trial](https://doi.org/10.1371/journal.pone.0121478) · [Counts and intervals](randomized_response.csv)

A prognosis from 198 people in a separate rivastigmine patch cohort changed the estimated contrast to +62.4 points. Its 95% interval was only 1.4% narrower than the unadjusted interval computed by the same method. Its Brier score was 0.317, worse than both the source prevalence (0.305) and direct weighting of the source observations (0.305). All 30 baseline ADCS-ADL scores fell within the observed source range. The pilot gives a reason to study preservation of function. ParticleGAN added little precision and gives no basis for selecting patients. [Source cohort and attrition](../functional_transport/README.md) · [Forecast comparison](adjustment.csv)

## Does higher exercise intensity improve cognition more?

EXERT randomized 296 sedentary adults with amnestic mild cognitive impairment equally to aerobic exercise or trainer-supported stretching, balance and range-of-motion exercise. The trial compared exercise intensity in people at an earlier disease stage than the home-exercise pilot. Averaged over months 6 and 12, the registry’s higher-is-better cognitive composite changed by −0.146 with aerobic exercise and −0.068 with stretching among 124 and 126 analyzed participants. Aerobic minus stretching was −0.078 standardized points (approximate 95% CI −0.223 to +0.067 using the published contrast SE of 0.074). The primary comparison was inconclusive. Daily-function scores also showed no clear difference (ADCS-ADL-MCI, P = .4). The registry and paper use differing signs for some summaries. The signed contrast here follows the named registry arm means. [Trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC12019696/) · [Registry outcomes and group labels](https://clinicaltrials.gov/study/NCT02814526?tab=results)

The registry recorded at least one serious adverse event in 23/148 people in each arm from consent through 12 supervised months and six further unsupervised months. Equal observed counts leave uncertainty about uncommon harms. Both groups received supported exercise. This comparison gives no estimate of either program’s effect relative to usual activity. [Registry safety results](https://clinicaltrials.gov/study/NCT02814526?tab=results)

## Analysis and replay

This retrospective analysis uses previously examined public trials. A participant is counted once. Report the observed active-minus-control risk difference with a Newcombe 95% interval. The all-randomized bounds assign every missing active and control outcome in opposing directions. Those bounds describe this sample and exclude sampling uncertainty.

For each forecast, compute each participant’s observed outcome (0 or 1) minus their externally estimated probability. The difference of arm means gives the adjusted estimate. Compare interval widths using the same approximate Welch method for both estimates. Subtracting the constant source prevalence reproduces the unadjusted estimate and its Welch interval. Brier score is mean squared probability error, with smaller values better. Attrition can affect both estimates. Prognostic accuracy alone cannot identify who benefits from treatment. [Arm contrasts](randomized_response.csv) · [Adjustment results](adjustment.csv) · [Baseline coverage](support.csv)

The two source-only ParticleGAN settings use the released 0.16.2 wheel and the ALZ Unified v17 formulation. Replay 4,096 generated baseline and follow-up pairs from each frozen seed (22 and 251), restore source units, and count responses. Weight pairs by their proximity to each observed baseline using the original Gaussian kernel with bandwidth 0.6 source standard deviations. Average probabilities across the two seeds. The empirical comparator uses the same kernel and the measured source pairs. Treatment assignment and target follow-up are excluded from prediction. Both settings yield the same probabilities in these joint-model replays. [Model and source](../functional_transport/train.py) · [Formulation](../patient_outcomes/formulation.json)

Generated ADCS-ADL scores are rounded to whole points and clipped to 0–78 before classifying maintenance. The proximity weights use the continuous generated baseline.

Use the project’s participant-outcomes environment and run the following from the repository root.

```sh
python -B research/active_rehabilitation/response.py
python -B research/verify_formulation.py --check-pypi
```
