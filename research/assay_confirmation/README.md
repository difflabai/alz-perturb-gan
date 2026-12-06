# Which amyloid-screen results justify spending a neuronal retest?

The 15-neighbor rule found eight peptide confirmations in nine retests. ParticleGAN found six. Applying the second assay’s peptide thresholds directly to the first measurements found nine in a post hoc comparison, but eight of those nine compounds had first-screen cell counts below 90% of vehicle. Tioxolone was the exception. Keep a same-dose cell count and functional readout in the next confirmation.

Kondo and colleagues measured extracellular amyloid peptides and survival in cortical neurons from one familial APP donor. Of 1,168 identifiable chemical parents, 118 had a matched peptide retest on another clone from the same donor. The source selected 13 of 18 parents meeting all first-screen criteria and 105 of the other 1,150. The other 1,050 parents have unknown repeat outcomes. Selection limits the estimated hit rate to compounds that actually received a retest. Multiple library entries can represent the same parent. [Source measurements](../../paper_watch/drug_screen/amyloid/README.md) · [Parent-level coverage](coverage.csv)

We held out 45 parents from 39 scaffolds and fit on 73 parents. The first assay required Aβ42 at most 80% of vehicle, no increase in Aβ42/Aβ40 and surviving cells at least 90% of vehicle at 2 µM. The retest required Aβ42 at most 90% and no ratio increase at 1 µM. The limiting distance to these thresholds is the modeled margin. The retest omitted survival. Of the 45 held-out parents, 24 met both peptide thresholds. Nine random retests would find 4.8 on average. [Protocol](PROTOCOL.md) · [Measured pairs](pairs.csv)

## What carried into the second assay?

| Forecast | Mean absolute error | Events found in retest budget |
| --- | ---: | ---: |
| Unchanged first margin | 0.106 | 6 / 9 |
| Development median | 0.082 | 4 / 9 |
| Ridge | 0.074 | 6 / 9 |
| 15-neighbor median | 0.076 | 8 / 9 |
| ALZ v17 primary | 0.084 | 6 / 9 |
| ALZ v17 challenger | 0.084 | 6 / 9 |

Compared with the unchanged first margin, the primary reduced mean absolute error by 0.022 (95% whole-scaffold bootstrap interval 0.004 to 0.041). Its error exceeded ridge by 0.010 (0.002 to 0.018) and the local median by 0.008 (0.002 to 0.013). The prespecified promotion rule failed. [Paired errors](paired_errors.csv) · [Individual retest selections](retest_picks.csv)

We then tested an explanation for the weak direct baseline. Applying identical peptide thresholds at both doses gave 9/9 confirmations and error 0.060. A ridge regression using all three initial measurements to predict the two later peptide measurements gave 8/9 and error 0.062. These exploratory comparisons used the same reserved compounds after scoring. They need a new panel. The direct peptide rule rewards lower Aβ even when counts fall. Tioxolone had 101% of vehicle survival at 2 µM and 55% of vehicle Aβ42 at 1 µM. Published human use includes a local acne treatment. The assays supply neither repeat survival nor human brain exposure. Use it as a peptide-positive laboratory control if retesting, with neuronal survival, synapses and activity at the same exposure. [Sensitivity forecasts](sensitivity_forecasts.csv) · [Local clinical use of tioxolone](https://pubmed.ncbi.nlm.nih.gov/153995/)

## An electrical control after an amyloid challenge

In Gallo and colleagues’ cortical neuron experiment, Figure 3F shows mean burst amplitude near 53 mV untreated and 3 mV with 5 µM Aβ42. After one hour of Aβ42, adding 5 µM memantine during continued exposure gave about 53 mV at 72 hours. Memantine alone gave about 60 mV. The gain relative to Aβ42 alone was about 49 mV, compared with about 7 mV on the untreated background. Donepezil at 1 µM gave about 48 mV with the challenge and 39 mV alone. Drug-only controls change how much of an apparent recovery can be attributed to altered baseline excitability. Each comparison uses approximate plotted means. The observations are patched neurons, and the group summaries do not supply a donor-level interaction interval. [Primary experiment, Figures 2D and 3F](https://pmc.ncbi.nlm.nih.gov/articles/PMC11633364/) · [All four functional comparisons](functional_context.csv)

Memantine is an electrical positive control for this next cell experiment. Measure a deficit before adding treatment, follow the untreated course and compare function with drug alone. The confirmatory peptide experiment supplied no electrical or cognitive outcomes. Saracatinib illustrates the distance between these endpoints. It increased burst amplitude under Aβ42 here, while a randomized clinical trial did not demonstrate an effect on its primary cerebral glucose-metabolism endpoint. [Neuronal experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC11633364/) · [Randomized saracatinib trial](https://pubmed.ncbi.nlm.nih.gov/31329216/)

## Reproduction

Four new fits use the ALZ Unified v17 formulation with the released ParticleGAN 0.16.2 wheel. Each variant uses seeds 22 and 251, 64 particles, 16 latent dimensions and 3,000 updates. The ALZ generator, critic and particle learning rates are 0.014, 0.021 and 0.0406. The primary uses transport ε = 0.35 and ρ = 6.0, and the challenger uses ε = 0.45 and ρ = 7.5. Both variants gave identical two-seed forecasts in this run. The receipts record development error at 300, 1,000 and 3,000 updates. [Formulation](../patient_outcomes/formulation.json) · [Training curves and weights](fits/) · [Forecast errors and all threshold counts](performance.csv)

Run these commands from the repository root in the project’s Python 3.11 environment. Source recovery uses RDKit 2025.9.6. The source recovery reads the tracked Kondo sample table. The replay recomputes all forecasts and scores from the archived weights. The figure or table source check verifies the original published asset.

```bash
python -m pip install -r research/participant_outcomes/requirements.txt rdkit==2025.9.6 openpyxl==3.1.5
python -B research/verify_formulation.py --check-pypi
python -B research/assay_confirmation/recover.py
python -B research/assay_confirmation/evidence.py --check-sources
python -B research/replay_treatment.py
```
