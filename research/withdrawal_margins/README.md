# What does stopping donepezil cost in moderate-to-severe Alzheimer’s disease?

Continuing donepezil gave community-dwelling patients a mean 1.9-point cognitive advantage over 52 weeks (95% CI 1.3 to 2.5). First-year nursing-home placements were documented in 46/149 people assigned to stop versus 26/146 assigned to continue.

## What happened to patients

DOMINO-AD randomized 295 people who had been taking donepezil for at least three months and had moderate-to-severe Alzheimer’s disease. Both memantine allocations contribute to the comparison of continuing 10 mg/day versus discontinuing donepezil. Across visits, stopping led to more impairment on the Bristol Activities of Daily Living Scale by 3.0 points (95% CI 1.8 to 4.3). The confidence interval crosses the trial’s 3.5-point threshold for an important difference. The 1.9-point mean cognitive difference exceeded the 1.4-point SMMSE threshold, although its interval included smaller benefits. The trial reported 188 serious adverse events across four groups and no clear group difference in serious events or death. These participants had already tolerated treatment. [DOMINO-AD trial](https://doi.org/10.1056/NEJMoa1106668)

The difference in documented first-year placement was **13.1 more per 100 assigned to stop** (unadjusted 95% CI 3.3 to 22.5). Twenty-one people in the stopping groups and 13 in the continuing groups withdrew before placement or a known death. Assigning each unknown placement outcome in either direction gives a difference from +4.2 to +27.2 per 100. Those limits address missing records alone. Death before placement competed with admission. The published time-to-event analysis estimated a hazard ratio of 2.09 (1.29 to 3.39) in the randomized first year, and 0.89 (0.58 to 1.35) over the next three years. Later care was no longer fixed by assignment. [Placement follow-up](https://pubmed.ncbi.nlm.nih.gov/26515660/) · [Annual event counts](../combination/annual_flow.csv) · [Randomized absolute differences](absolute.csv)

## Does borrowing from the earlier trial change the conclusion?

AWARE randomized 202 patients whose benefit remained uncertain after open-label donepezil. Continuation gave a 1.13-point MMSE advantage after 12 weeks among observed cases. We reconstructed its standard error from the rounded two-sided P=.02. Varying that P value from .015 to .025 gave model forecasts of 0.63–0.64 points. DOMINO used the standardized test over a full year in a different population. [AWARE trial](https://pubmed.ncbi.nlm.nih.gov/16599649/) · [Rounding sensitivity](sensitivity.csv)

ParticleGAN forecast a 0.64-point cognitive loss on stopping and the earlier trial alone forecast 1.13. Both understated DOMINO’s 1.9-point loss. Borrowing from the model could not rule out losing 1.4 points. The direct randomized cognitive, functional and placement evidence favors continuation for this previously treated population. The analysis does not identify an individual who can stop without loss.

| Evidence used | Estimated loss (SMMSE points lost) | Upper 97.5% bound | Margin cleared | Chance of false clearance at the margin |
| --- | ---: | ---: | --- | ---: |
| Later trial alone | 1.90 | 2.50 | No | 2.50% |
| Prior centered on zero harm | 1.52 | 2.06 | No | 14.73% |
| Earlier trial estimate | 1.75 | 2.28 | No | 2.44% |
| Half the earlier estimate | 1.63 | 2.17 | No | 6.56% |
| Linear regression | 1.69 | 2.23 | No | 3.91% |
| Observed-data kernel | 1.67 | 2.21 | No | 4.78% |
| ParticleGAN, unguarded | 1.65 | 2.18 | No | 5.83% |
| ParticleGAN, with training-range check | 1.65 | 2.18 | No | 5.83% |

The threshold is 1.4 points. The upper bound uses the trial estimate alone in the first row and a normal prior in the borrowing rows. At the primary cap, the prior can contribute up to 20% of the combined precision. We hold the earlier results and the new trial’s standard error fixed. The last column describes repeated trials when the true harm is exactly the margin. It is not the chance of harm to an individual. The two ParticleGAN settings gave identical estimates. [Estimates across margins and borrowing weights](borrowing.csv) · [Forecast errors](errors.csv) · [Outcomes under alternative true effects](operating.csv)

### Calibrating the decision

Let the later estimate be `y`, its standard error `s`, the historical center `c`, the maximum acceptable loss `m`, and the prior-to-trial precision ratio `r`. The nominal rule clears withdrawal when `y < m + r(m − c) − 1.96 s √(1+r)`. With a fixed earlier study, the chance of clearing a true loss of `m` depends on both the forecast and the margin. To retain a 2.5% conditional error under the normal approximation for every fixed prior, the cutoff for `y` must return to `m − 1.96 s`. Thus calibration gives the same decision as the later trial alone in this one-dimensional comparison. This result is conditional on the stated sampling model and standard error. [Decision calculation](evaluate.py) · [Calibrated results](decision.json)

## Reproduction

Seven forecasts were frozen from the earlier contrast before the numerical comparison with the later trial. The outcomes of these published trials were available while writing the design. The four saved ParticleGAN fits use the ALZ Unified v17 formulation, two seeds per setting, and eight development drug programs from the other two diseases. Statistical transfer between those programs and withdrawal studies is uncertain. A shared-range check tests only the historical estimate divided by its standard error. [Analysis protocol](PROTOCOL.md) · [Forecast snapshot](https://github.com/difflabai/alz-perturb-gan/blob/d51b712/research/withdrawal_margins/forecasts.csv) · [Shared formulation](../patient_outcomes/formulation.json)

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B research/withdrawal_margins/project.py
python -B research/withdrawal_margins/evaluate.py
python -B research/withdrawal_margins/clinical.py
python -B research/withdrawal_margins/sensitivity.py
python -B research/verify_formulation.py --check-pypi
```
