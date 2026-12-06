# What do the donanemab trials say about a patient’s chance of benefit?

Two randomized comparisons inform different decisions. **For starting donanemab**, TRAILBLAZER-ALZ 2 estimated that 47% of participants with low or medium tau had no decline on the Clinical Dementia Rating–Sum of Boxes at one year with the original donanemab regimen, versus 29% with placebo. This is an 18-point net difference. Taking the rounded arm estimates as given, **18% to 47%** could have avoided decline specifically because of treatment. Both arms declined on average by week 76. In the combined tau population, the mean advantage was 2.92 iADRS points (95% CI 1.51 to 4.33). [TRAILBLAZER-ALZ 2, Table 2 and eTable 6](https://doi.org/10.1001/jama.2023.13239) · [Bounds from the one-year estimates](reported_bounds.csv)

**For choosing the titration schedule**, TRAILBLAZER-ALZ 6 reported MRI-detected edema or effusion (ARIA-E) through week 76 in 33/212 with gradual titration and 50/207 with the original schedule. The net difference was 86 fewer people per 1,000 (95% interval 9 to 162 fewer). The measured rates allow **86 to 242 per 1,000** to have avoided ARIA-E specifically because of gradual titration, and 0 to 156 per 1,000 to have experienced it only under gradual titration. The difference between those two fractions is fixed by the arm rates. For symptomatic ARIA-E, 6/212 versus 10/207 gives a prevention range of 20 to 48 per 1,000. These figures treat arm estimates as fixed. The conservative sampling envelope for symptomatic prevention runs from 0 to 93 per 1,000. [Titration trial](https://doi.org/10.1016/j.tjpad.2025.100266) · [Event counts and sampling envelopes](event_bounds.csv)

Standardizing to the pooled APOE genotype distribution gave nearly the same overall ARIA-E prevention bounds, 86 to 241 per 1,000. Only 21 participants in each arm were ε4 homozygotes. Genotype-specific estimates are correspondingly uncertain. The titration trial did not measure cognitive or functional change. The two trials cannot establish which people would both avoid edema under gradual titration and retain daily function because of donanemab. [Safety counts and subgroup denominators](../treatment_timing/clinical_counts.csv) · [Titration and MRI monitoring](../treatment_timing/README.md)

## Can the model recover the trial’s arm risks?

The model source endpoint was recorded ARIA-E through week 24, used to forecast additional first recorded events through week 76. We pooled two seeds, weighted arms equally and used only source outcomes to choose a single event cutoff. The calibrated cutoff minimizes the largest absolute arm-risk error on these draws. At that cutoff the two signed errors are equal and opposite. Raising the cutoff lowers both risks, and lowering it raises both. Either change preserves or worsens the larger error. [Source estimates](source_risks.csv) · [Frozen design and numerical sensitivity amendment](PROTOCOL.md)

| Source risk | Gradual | Original | Comparator minus active (points) |
|---|---:|---:|---:|
| Recorded | 13.68% | 23.67% | +9.99 |
| Cutoff at zero | 18.40% | 18.40% | +0.00 |
| Clipped linear probability | 18.88% | 19.48% | +0.61 |
| Calibrated cutoff | 18.58% | 18.77% | +0.20 |

With the primary model, changing the cutoff can produce source risk contrasts from +0.00 to +13.94 percentage points. Even the best common cutoff left a 4.90-point error in at least one arm. With the calibrated cutoff held fixed, eight fresh batches of simulated draws gave contrasts from +0.15 to +0.26 points. These batches measure numerical variability only. Pairing draws at the same latent noise value is one arbitrary assignment of counterfactuals and supplies no patient-level validation. [Threshold diagnostics](cutoffs.csv) · [Independent draws](resamples.csv)

## Does calibration improve prediction of subsequent events?

Almost all first ARIA-E cases had occurred by week 24. Extrapolating a constant event rate from that period overpredicted later cases. On the primary evaluation, **the calibrated readout did not beat all three prespecified references**. Negative Brier differences favor calibration. The bounds give the two arms equal weight and treat predictions as fixed. This study revisits publicly known outcomes from the prior attempt. It provides a retrospective check of the readout. [All forecasts](forecasts.csv) · [All loss comparisons](paired.csv)

| Reference | Calibrated minus reference Brier loss | Paired 95% bounds |
|---|---:|---:|
| Original cutoff | +0.00331 | +0.00298 to +0.00340 |
| Empirical source rates | -0.00642 | -0.01026 to -0.00227 |
| Carry-forward | +0.12019 | +0.09423 to +0.12858 |

## Reproduce

This study replays the two variants and two seeds trained in the timing study, using ParticleGAN 0.16.2 and the identical ALZ `unified_v17` formulation. Each seed generates 4,096 draws per arm for the primary calculation. All outcome counts and curves come from randomized groups. The synthetic draws add no participants. From the repository root, run the integrated replay to regenerate the results. [Formulation](../patient_outcomes/formulation.json) · [Source training and trial data](../treatment_timing/README.md) · [Individual effect bounds from marginal distributions](https://doi.org/10.1016/j.jeconom.2019.04.012)

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
python -B research/replay_treatment.py
```
