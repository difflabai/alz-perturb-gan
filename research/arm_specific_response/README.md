# Can home exercise preserve daily function without adding to caregiver distress?

At 24 weeks, **4 of 15 people assigned home exercise retained their baseline daily-function score and had a caregiver reporting no increase in distress**, compared with **0 of 15 on usual care**. The difference in documented response was +26.7 percentage points (Newcombe 95% CI +0.9 to +52.0). With only four responses, the two-sided Fisher exact P value was 0.100. These data justify testing this joint outcome in a larger study. [Holthoff trial and participant file](https://doi.org/10.1371/journal.pone.0121478)

People with mild to moderate Alzheimer’s disease were offered caregiver-supported seated leg exercise three times a week for 12 weeks. The 24-week assessment occurred 12 weeks after training ended. We paired the person’s ADCS-ADL score with their own caregiver’s distress ratings for 12 neuropsychiatric symptoms. Changes in caregiver time and physical workload were unmeasured.

| At week 24 | Home exercise (15 dyads) | Usual care (15 dyads) |
| --- | ---: | ---: |
| Daily function at least at baseline | 8 | 1 |
| Symptom-related caregiver distress at or below baseline | 5 | 3 |
| Met both criteria | 4 | 0 |
| Joint status unresolved | 3 | 1 |

Of the eight exercise participants whose daily function was maintained, four had a caregiver whose symptom-related distress increased. Even if the one unresolved usual-care dyad met both criteria and all three unresolved exercise dyads failed, the sample difference would be +20.0 points. At the other extreme it would be +46.7 points. These bounds describe the 30 randomized dyads. The original trial’s adjusted week-24 mean difference in caregiver burden was −2.29 (95% CI −5.20 to +0.62). Caregivers knew their assignment. [Item reconstruction and missingness calculations](clinical.json) · [Trial, Table 2](https://doi.org/10.1371/journal.pone.0121478)

### Another way to support a person and their caregiver

The independent COPE trial randomized 237 community-dwelling dementia dyads to a home program or an educational telephone control. Clinicians assessed capabilities and coached families on adapting tasks, safety and stress management. At four months, 64/102 assessed COPE dyads and 48/107 controls had resolved at least one problem the caregiver had identified. Adjusted mean effects favored COPE on instrumental daily function (+0.32, 95% CI +0.09 to +0.55) and caregiver well-being (+0.22, +0.08 to +0.36). Patient outcomes were similar at nine months. COPE provides a practical comparison for a future trial of caregiver-supported exercise. The two trials did not compare the programs directly. [COPE randomized trial](https://pubmed.ncbi.nlm.nih.gov/20810376/)

## Can separate arm models forecast a treatment difference?

We tested the previously reported endpoint of maintenance of daily function at both 12 and 24 weeks. The shared model had produced the same probability of joint response for both arms. Here each arm received its own 3,000-update fit using only that arm’s training participants. We predicted the other half of the trial and then exchanged halves. This doubles total training per comparison. The same trial supplied both halves. [Earlier shared-model result](../paired_response/README.md) · [Design and decision rule](PROTOCOL.md)

The documented active-minus-comparator differences in the two evaluation halves were **+37.5 and +42.9 percentage points**. Lower Brier scores indicate more accurate participant-level probability forecasts. Contrast error is the average absolute difference between predicted and observed treatment differences across the two halves, in percentage points.

| Method | Overall Brier score | Forecast difference, half 0 (pp) | Forecast difference, half 1 (pp) | Mean contrast error (pp) |
| --- | ---: | ---: | ---: | ---: |
| Shared ALZ primary | 0.2014 | +0.0 | +0.0 | 40.2 |
| Shared ALZ challenger | 0.2014 | +0.0 | +0.0 | 40.2 |
| Separate ALZ primary | 0.1641 | +41.7 | +35.3 | 5.9 |
| Separate ALZ challenger | 0.1641 | +41.7 | +35.3 | 5.9 |
| Training joint rate by arm | 0.1627 | +37.5 | +33.3 | 4.8 |
| Pooled training joint rate | 0.2021 | +0.0 | +0.0 | 40.2 |
| Product of component rates by arm | 0.1670 | +29.7 | +29.6 | 10.5 |

The primary separate-arm fit reduced mean contrast error from 40.2 to 5.9 percentage points. The training joint rate by arm achieved 4.8 points and a lower Brier score. Neither separate-arm variant beat all required references on both measures in both halves. The forecasts estimate arm-level rates. The observed outcomes above come from participants. [Held-out scores and contrasts](heldout.csv) · [Overall scores](comparison.csv) · [Decision](decision.json)

## Reproduce

Run the following commands from the repository root in Python 3.11. The online verifier checks the current ParticleGAN release and hashes the published wheel before comparing installed Python sources. The two forecast runs reload all 16 separate-arm checkpoints.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
python -B research/verify_formulation.py --check-pypi
python -B research/arm_specific_response/forecast.py prepare
python -B research/arm_specific_response/forecast.py freeze 0
python -B research/arm_specific_response/forecast.py freeze 1
python -B research/arm_specific_response/score.py
python -B research/arm_specific_response/clinical_outcomes.py
```

To repeat a fit in a fresh checkout, run `python -B research/arm_specific_response/forecast.py fit 0 comparator primary 22`. Both variants used the shared ALZ Unified v17 formulation on ParticleGAN 0.16.2 with seeds 22 and 251. Each fit records its arm-specific training table hash, optimizer rates and learning curve. [Reference formulation](../patient_outcomes/formulation.json) · [Weights and training receipts](fits)
