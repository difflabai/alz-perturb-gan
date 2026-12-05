# Forecasting cognitive benefit in Alzheimer’s trials

The simple training-trial median predicted cognitive benefit slightly better than either ParticleGAN setting. For a practical choice between rivastigmine formulations, the direct IDEAL trial found a similar average cognitive effect with substantially less nausea and vomiting on the patch. The model learned from oral trials and cannot infer the effect of changing the route.

A separate same-drug replication study examines replication across four anti-amyloid antibody programs. [Replication results](../trial_replication/README.md)

## Trial-level validation

The dataset contains 19 placebo-controlled dose or formulation contrasts from 14 studies of three cholinesterase inhibitors over 12–26 weeks. Lower ADAS-Cog change favors active treatment. All arms of the same study stayed together. Nine studies supplied the training data. Five held-out studies supplied eight contrasts, covering donepezil and galantamine. All three drugs had at least two training studies. The split gives no internal estimate of how well rivastigmine transfers. We checked it separately in IDEAL. [Hansen et al., Figure 1 and Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC2546466/) · [Source figure](https://pmc-oa-opendata.s3.amazonaws.com/PMC2546466.1/cia0302-211-01.jpg) · [Transcribed doses and confidence limits](trials.csv)

| Forecast | Mean absolute error | Correct direction, trial-weighted |
| --- | ---: | ---: |
| No effect | 2.690 | 0.0% |
| Pooled study median | 0.453 | 100.0% |
| Class median with two pooled pseudo-trials | 0.453 | 100.0% |
| Unified v17 primary | 0.464 | 100.0% |
| Unified v17 challenger | 0.466 | 100.0% |

Errors are in ADAS-Cog points. Each study receives equal weight. A zero prediction earns a direction match only for an observed zero. For the primary fit, the mean error difference versus the class-median reference was +0.011 (paired whole-study bootstrap 95% interval -0.040 to +0.055). Both v17 settings missed the prespecified promotion threshold. [Arm-level predictions and observed confidence intervals](reserved_predictions.csv) · [Errors by trial](trial_errors.csv) · [Scores, coverage and uncertainty](scores.json)

## Two treatment comparisons

**Rivastigmine formulation.** IDEAL randomized 1,195 people with probable Alzheimer’s disease. After 24 weeks, oral rivastigmine and the 9.5 mg/24 h patch each had a 1.6-point ADAS-Cog advantage over placebo in the published analysis. The primary v17 oral forecast was a 2.74-point advantage and the empirical forecast was 2.69. The US label reports 1.8 points for each formulation. On the ADCS-ADL daily-function scale, mean changes were −0.1 with the patch, −0.5 with capsules and −2.3 with placebo. Nausea occurred in 7.2%, 23.1% and 5.0%, respectively. Vomiting occurred in 6.2%, 17.0% and 3.3%. These data support testing route-specific tolerability alongside symptomatic benefit. The two oral rivastigmine fitting reports used different trials from IDEAL. [Primary study](https://doi.org/10.1002/gps.1788) · [Trial registration](https://clinicaltrials.gov/study/NCT00099242) · [US label](https://www.accessdata.fda.gov/drugsatfda_docs/label/2007/022083lbl.pdf) · [European product information, study 1](https://www.ema.europa.eu/en/documents/product-information/exelon-epar-product-information_en.pdf)

**Galantamine and daily function.** The Japanese GAL-JPN-5 study enrolled 580 participants after the latest study in the fitting library. At 24 weeks, the 24 mg/day arm had an adjusted −2.59-point ADAS-J Cog difference from placebo (95% CI −3.74 to −1.44). The difference between raw arm means was −2.56. The pooled forecast was −2.69, primary v17 −2.77, challenger −2.76 and the precision-weighted forecast −2.80. On the Disability Assessment for Dementia the adjusted difference was +0.5 points (95% CI −1.5 to +2.4). Nausea affected 32/194 on this dose and 11/194 on placebo. The evidence for cognitive symptoms is clearer than the evidence for preserved daily function at this dose and duration. [Registered trial outcomes and harms](https://clinicaltrials.gov/study/NCT00814801?tab=results)

Keep direct randomized cognitive, functional and tolerability measurements as references for treatment research. This small ingredient-only model adds no demonstrated value for choosing among these treatments or extrapolating to a new molecule, an individual or long-term independence. A prospective repurposing decision still needs a new intervention with measured patient-relevant function.

## Reproduce the forecasts

The entry point uses the ALZ NeuroKO Unified v17 formulation on ParticleGAN 0.16.2. The generator and critic each have two 96-unit tanh layers. Each of two seeds runs 3,000 updates for each transport setting. Effective generator, critic and particle learning rates are 0.014, 0.021 and 0.0406. Training used 0.15 jitter and sampling used 0.25. The primary uses epsilon 0.35 and rho 6. The challenger uses epsilon 0.45 and rho 7.5. Patient outcomes supply new targets for training from scratch. [Exact settings](formulation.json) · [ALZ reference implementation](https://github.com/difflabai/alz-perturb-gan/blob/c47faa214435cd60560d8aecb2145315408a6957/paper_watch/alztest/harness.py) · [Released wheel](https://pypi.org/project/particlegan/0.16.2/)

From the repository root, use Python 3.11 in a clean environment. The recorded fits used NumPy 1.26.4, pandas 1.5.3 and CPU execution with PyTorch 2.14.1+cu130. `--refit` replaces the four local inference checkpoints. Omitting the flag reloads them and verifies the individual forecasts before regenerating both validation rounds.

```sh
python -m pip install -r research/patient_outcomes/requirements.txt
python research/patient_outcomes/reproduce.py
python research/patient_outcomes/reproduce.py --refit
```

The release wheel SHA-256 is `5d5fe74b8c7f3c01897544f8018885e0a91a8e243bfc1c5ea2a017c58cef20a2`. Figure 1 JPEG SHA-256 `e56987ae389714d0f8fb21dc65d1d536bb79b254fd3d672685b08b9725a887b0`. Each fit records its training-table hash, effective rates, three training-error checkpoints and per-condition forecasts. The fixed study split and trial tables allow independent rescoring. The external checks use published studies. None was a prospective clinical test. [Prespecified comparisons](PROTOCOL.md) · [Trial split](split.json) · [Fits and learning curves](fits) · [Second forecast](second_forecast.json)

The project also includes a patient-level analysis of home exercise and daily function. [Participant-level results](../participant_outcomes/README.md)

## When an established treatment is withdrawn

The continuation study tests whether the initiation-trial forecasts carry over after patients have already received treatment. [Galantamine and donepezil withdrawal outcomes](../treatment_withdrawal/README.md)
