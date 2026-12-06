# Does donepezil preserve cognition and daily function in severe Alzheimer’s disease?

Three independent 24-week trials found a cognitive advantage with donepezil in severe Alzheimer’s disease. Their estimated differences ranged from **4.8 to 9.0 points on the Severe Impairment Battery**. Evidence for preserving daily activities was less consistent. In the Swedish nursing-home trial, about nine more people per 100 stopped treatment because of adverse events.

## What changed for the people in the trials?

In Sweden, 248 nursing-home residents with Mini-Mental State Examination scores of 1–10 received placebo or oral donepezil, initially 5 mg/day with escalation up to 10 mg/day. The investigators reported a six-month between-group difference of 5.7 points on the Severe Impairment Battery (95% CI 1.5–9.8) and 1.7 on the activities-of-daily-living scale for severe dementia (0.2–3.2). Adverse events led to withdrawal in 20/128 versus 8/120. The crude excess was 9.0 per 100 (Newcombe 95% CI 1.0–16.9). Only 95 and 99 participants, respectively, completed the study, making the treatment of missing measurements consequential. [Swedish trial](https://pubmed.ncbi.nlm.nih.gov/16581404/) · [Withdrawal calculation](absolute.csv)

| Independent trial | Cognitive difference favoring donepezil |
| --- | ---: |
| Black, 343 randomized | 5.32 SIB points |
| Homma, 10 mg/day versus placebo in Japan | 9.0 SIB points |
| Jia, 38 hospitals in China | 4.8 SIB points (95% CI 1.56–8.08) |

Black also reported a favorable clinician-rated global result. Differences in everyday activities and caregiver burden were inconclusive. In Japan the 5 mg/day arm had a 6.7-point SIB advantage against the same placebo group. The two dose comparisons share participants. In China, 11 participants taking donepezil and 18 on placebo experienced serious adverse events. These findings support a short-term symptomatic cognitive benefit in severe disease. They leave the duration of benefit and the likelihood of any one person retaining a valued activity uncertain. [Black](https://pubmed.ncbi.nlm.nih.gov/17664405/) · [Homma](https://pubmed.ncbi.nlm.nih.gov/18391486/) · [Jia](https://pubmed.ncbi.nlm.nih.gov/28157100/)

## Did the forecast add information?

The Swedish estimate fell inside the training range. ParticleGAN returned **3.33 SIB points**. Its mean absolute error across the three independent cohorts was 3.04 points. Reusing the Swedish estimate of 5.7 gave an error of 1.53 points. Each cohort contributes equally to this descriptive comparison of one drug program. The same earlier estimate also outperformed ParticleGAN on the historical cases accepted by the range check.

## How often did the range check return a forecast?

The check accepted 3 of five historical programs in this repository. The table shows mean absolute error in units of the earlier estimate’s standard error. Every method is scored on the same accepted cases in the middle column. The last column uses the earlier measured estimate wherever the method abstained. Each program contributes once. A blank in the returned-prediction column means abstention. [Coverage and errors](coverage.csv) · [New clinical estimates in original units](clinical.csv)

| Method | All five | Accepted programs only | All five with fallback |
| --- | ---: | ---: | ---: |
| ParticleGAN primary | 1.40 | 1.09 | 1.56 |
| ParticleGAN challenger | 1.40 | 1.09 | 1.56 |
| Earlier estimate | 1.33 | 0.71 | 1.33 |
| Half the earlier effect | 1.47 | 1.06 | 1.54 |
| No effect | 1.88 | 1.85 | 2.01 |
| Linear regression | 2.16 | 1.08 | 1.55 |
| Kernel on observed programs | 1.18 | 1.10 | 1.56 |

The four checkpoints use ParticleGAN 0.16.2 and the ALZ Unified v17 training code. Eight drug programs from the other two diseases supplied the original training data. This analysis reuses their weights and evaluates the two seeds per setting on a new program. The primary and challenger gave the same predictions. This check is retrospective, and the range rule was motivated by a known error. Synthetic draws add no clinical observations. [Protocol](PROTOCOL.md) · [Source estimate](anchor.csv) · [Validation estimates](outcomes.csv) · [Original training and checkpoints](../vitamin_d_transfer/README.md)

## Reproduce the analysis

Run these commands from the repository root in the participant-model environment. The first replay verifies the original checkpoint receipts and reads only earlier estimates and development data to produce the forecasts.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B research/forecast_support/forecast.py
python -B research/forecast_support/score.py
python -B research/forecast_support/absolute.py
python -B research/verify_formulation.py --check-pypi
```
