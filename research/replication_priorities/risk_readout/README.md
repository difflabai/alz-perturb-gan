# Can source calibration predict antibody-associated edema in a new population?

In a separate lecanemab clinic, 57 of 468 patients developed MRI-detected swelling or effusion (ARIA-E) during available follow-up. Changing the primary model’s event readout raised its expected case count from 7.9 to 43.7. Direct CLARITY trial rates by APOE ε4 copy number predicted 53.4. The aggregate improvement hid a clinically important error. Among patients with two copies, the calibrated model predicted 51.1% risk and the clinic observed 13/55 (23.6%). For one copy, it predicted 4.0% and the clinic observed 29/241 (12.0%). The calibrated Brier score worsened from 0.1162 to 0.1182, versus 0.1064 for the trial rates. A lower score means more accurate patient probabilities. These forecasts cannot support individual MRI surveillance decisions. [Clinic outcomes and selection criteria](../external/README.md) · [Clinic scores](clinic_scores.csv) · [Genotype forecasts](forecasts.csv)

In the separate donanemab trial the revised readout reduced average error in excess ARIA-E risk across genotypes from 19.53 to 14.65 percentage points. The empirical lecanemab subgroup frequencies did better at 10.01 points. Changing antibodies, schedules and ascertainment can change risk. ARIA-E is a safety endpoint and does not measure memory or daily function. [Corrected CLARITY safety analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC11234521/) · [TRAILBLAZER-ALZ 2](https://doi.org/10.1001/jama.2023.13239)

## Accuracy in the later randomized trial

Errors are in percentage points. Each disjoint subgroup and each arm receives equal weight. Neither setting met the protocol’s criterion for further validation. [Design recorded before computing the new forecasts](PROTOCOL.md) · [Trial scores](trial_scores.csv)

| Method | Mean error in treatment difference | Mean error in arm risks |
| --- | ---: | ---: |
| Source subgroup | 10.01 | 5.16 |
| Zero difference | 24.30 | 12.15 |
| Primary hard | 19.53 | 11.80 |
| Primary continuous | 16.91 | 9.60 |
| Primary calibrated | 14.65 | 7.45 |
| Challenger hard | 19.54 | 11.81 |
| Challenger continuous | 17.68 | 10.07 |
| Challenger calibrated | 14.96 | 7.48 |

## Reproduce the fits and scores

From the repository root, use Python 3.11 on CPU. The treatment requirements pin the released ParticleGAN wheel version, PyTorch and NumPy. Both settings use 3,000 updates and seeds 22 and 251. The training command verifies the ALZ formulation’s SHA-256 and each seed’s original hard event fractions. Training and calibration use only the earlier trial. The evaluation command reads outcomes from the other population. All three commands check the saved results by default. [Shared ALZ settings](../inputs/formulation.json) · [Original individual training records](https://github.com/difflabai/alz-perturb-gan/tree/9730b16b14f5297135b87036c46fc07e3fd7f26f/research/subgroup_transfer/fits) · [Source-trial counts](development.csv) · [Evaluation data](evaluation.csv)

```sh
python3.11 -m venv .venv-treatment
.venv-treatment/bin/python -m pip install -r research/replication_priorities/risk_readout/requirements.txt
.venv-treatment/bin/python research/replication_priorities/risk_readout/train.py --check-pypi
.venv-treatment/bin/python research/replication_priorities/risk_readout/train.py
python3 research/replication_priorities/risk_readout/calibrate.py
python3 research/replication_priorities/risk_readout/evaluate.py
```
