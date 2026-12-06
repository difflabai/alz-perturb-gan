# Does Fortasyn Connect delay a dementia diagnosis?

LipiDiDiet gives a reason to study cognitive and daily function in prodromal Alzheimer’s disease. It did not demonstrate that the drink delays a dementia diagnosis. Over three years, 66 of 153 assigned the drink and 70 of 158 assigned an isocaloric control were diagnosed. That is 1.2 fewer recorded diagnoses per 100, with a 95% interval from 12.0 fewer to 9.8 more. The published time-to-dementia comparison also found no clear group difference. [Three-year trial](https://doi.org/10.1002/alz.12172)

## Cognition, function and follow-up

Participants aged 55–85 with prodromal AD were assigned a daily 125 mL multinutrient drink or control. At 24 months, the prespecified cognitive composite difference was 0.098 standard-score units (95% CI −0.041 to 0.237). The secondary Clinical Dementia Rating–Sum of Boxes (CDR-SB), which combines cognition and function, favored treatment by 0.60 points (95% CI 0.19 to 1.01 less worsening). Serious adverse events occurred in 34 versus 30 participants. Investigators judged none related to treatment. [Two-year trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC5697936/)

At 36 months the longitudinal estimates favored the drink on the cognitive composite by 0.212 units (95% CI 0.044 to 0.380) and on CDR-SB by 0.90 points (95% CI 0.19 to 1.62 less worsening). Of the 311 randomized participants, 162 completed the three-year study and 81 contributed eligible efficacy observations at the final visit. Earlier eligible observations also entered the model. Continuing was voluntary, and the efficacy analysis censored observations after starting open-label product or AD medication following diagnosis. A later conference report added 38 still on blinded treatment at year four. A trial designed around sustained daily function with ongoing outcome collection after treatment changes would help resolve the practical value. [Three-year report](https://doi.org/10.1002/alz.12172) · [Longer extension](https://doi.org/10.1002/alz.078513)

## What the model predicted

At 24 months, 62 versus 59 people had a recorded diagnosis. Year three added 4 and 11 diagnoses, respectively. Among the original participants without a diagnosis recorded at month 24, that is 4/91 and 11/99. The denominator includes people who left follow-up. Two additional unobserved diagnoses in the active arm alone would reverse the direction of the three-year crude difference. This sensitivity calculation makes no assumption about who developed dementia after leaving. [Two-year trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC5697936/) · [Three-year trial](https://doi.org/10.1002/alz.12172)

ParticleGAN forecast a 21.3% chance of a newly recorded diagnosis in each arm. The observed fractions were 4.4% and 11.1%. Its equally weighted Brier score was 0.0898, compared with 0.0922 for extrapolating the two observed arm rates and 0.0775 for carrying forward the recorded counts. Carry-forward assigns zero probability to any additional diagnosis, which incurred a worse log score once events occurred. The model missed the primary decision rule. [Scores](metrics.csv) · [Weighted scores](weighted_scores.csv)

## Reproduction

The primary and challenger models use the ALZ Unified v17 recipe in ParticleGAN 0.16.2, 3,000 updates each and seeds 22 and 251. Changing the treatment arm changed the continuous generator scores in every fit. With the same random inputs for both arms, none of the 4,096 paired draws per fit changed its binary event classification. [Matched-draw check](arm_diagnostics.csv) For a same-cohort forecast the already recorded events can still produce different cumulative probabilities. The clinical comparisons use published counts. These retrospective forecasts use the source counts and duration alone. [Design](PROTOCOL.md) · [Formulation](../patient_outcomes/formulation.json) · [Fit receipts and learning curves](fits/) · [Per-seed probabilities](seed_risks.csv)

Run from the repository root using the treatment research environment.

```sh
python -B research/verify_formulation.py --check-pypi
python -B research/nutrition_outcomes/analyze.py freeze
python -B research/nutrition_outcomes/analyze.py score
python -B research/nutrition_outcomes/diagnostics.py
python -B research/replay_treatment.py
```
