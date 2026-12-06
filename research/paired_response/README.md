# Did home exercise preserve daily function at both follow-ups?

**Daily function was maintained at both 12 and 24 weeks in 7/15 people assigned home exercise and 1/15 assigned usual care.** The difference in documented joint response was +40.0 percentage points (95% CI +8.2 to +63.9). [Randomized trial and participant records](https://pmc.ncbi.nlm.nih.gov/articles/PMC4401690/)

In a 30-person trial in mild to moderate Alzheimer’s disease, participants received usual care or 12 weeks of caregiver-supported, seated leg exercise at home. Daily function was measured at the end of treatment and 12 weeks later. A participant counted if their ADCS-ADL total was at least their own baseline at both visits. [Randomized trial and participant records](https://pmc.ncbi.nlm.nih.gov/articles/PMC4401690/)

| Linked outcome per randomized participant | Home exercise | Usual care |
| --- | ---: | ---: |
| Met first criterion | 10/15 | 5/15 |
| Met second criterion | 8/15 | 1/15 |
| Met both criteria | 7/15 | 1/15 |
| Joint outcome unresolved owing to missing data | 2 | 0 |

A participant with one recorded failure cannot meet both criteria. Counting every unresolved outcome in turn for or against the active arm puts the observed sample difference between +40.0 and +53.3 percentage points. This range measures missing-data uncertainty within these participants. The 95% interval above measures sampling uncertainty for documented joint response. [All linked counts](observed.csv) · [Estimates](decision.json)

The difference supports testing whether this specific, family-supported program preserves everyday function after training ends. Only one usual-care participant met both criteria, and each arm contained 15 people. The larger DAPA trial used a different, more intensive exercise program and found no improvement in daily function. It recorded four serious exercise-related adverse events. A confirmatory trial of the home program should measure caregiver time, injuries and persistence of function alongside adherence. [DAPA trial](https://doi.org/10.1136/bmj.k1675)

## How well did the model predict both outcomes?

We fit each model on half the participants, predicted response separately for the two randomized arms in the other half, then swapped halves. Each participant was evaluated once. The Brier score is the average squared error of a probability forecast, with lower values better. Both model variants learned the two outcomes jointly. The three comparison rules used counts from the same training participants. [Study design](PROTOCOL.md) · [Individual-weighted scores](scores.csv)

| Forecast | Test half 0 | Test half 1 | All participants |
| --- | ---: | ---: | ---: |
| Training joint rate by arm | 0.1836 | 0.1389 | 0.1627 |
| Product of training marginal rates by arm | 0.2021 | 0.1268 | 0.1670 |
| Pooled training joint rate | 0.2211 | 0.1803 | 0.2021 |
| ALZ Unified v17 primary | 0.2252 | 0.1742 | 0.2014 |
| ALZ Unified v17 challenger | 0.2252 | 0.1742 | 0.2014 |

Neither ParticleGAN variant beat all three simple forecasts in both halves. The arm-level forecasts did not meet the rule for further validation. In a follow-up diagnostic, we held the 4,096 latent draws fixed per seed and switched the treatment label. Raw component values moved, but zero joint classifications changed in any fit. Both variants therefore issued identical arm-specific joint probabilities. The treatment contrast they implied was zero in both held-out halves. [First training half](conditioning0.csv) · [Second training half](conditioning1.csv)

The arm-level frequencies characterize this small trial. They cannot identify which individual benefits from treatment.

## Reproduce

From the repository root in Python 3.11, run the following commands. The replay reconstructs the linked counts from the checksummed participant file and reloads all eight paired-response checkpoints. The PyPI check also compares installed ParticleGAN source files with the hash-verified release wheel.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
python -B research/verify_formulation.py --check-pypi
python -B research/paired_response/prepare.py
python -B research/paired_response/forecast.py 0
python -B research/paired_response/forecast.py 1
python -B research/paired_response/score.py
```

To repeat a fit in a separate checkout, run `python -B research/paired_response/model.py 0 primary 22`. Each variant ran for 3,000 updates per training half and seed on ParticleGAN 0.16.2. The two seeds, learning rates, transport settings and prior are the same as the ALZ reference. [Formulation](../patient_outcomes/formulation.json) · [Fit records and weights](fits)
