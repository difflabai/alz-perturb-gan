# Which concentrations reveal neuronal injury after a tau-screen hit?

Atorvastatin calcium reduced cortical neurite growth by at least 30% at consecutive doses beginning at 0.03 µM. In LEADe, adding atorvastatin to donepezil did not improve cognition or global function. Adverse-event discontinuations were 8.3 percentage points more frequent than with placebo.

Atorvastatin calcium passed the earlier tau and ATP retest. The EPA assay measured growing projections per neuron and neuron count at 48 hours in human iPSC-derived cortical neurons from one donor. At 0.03 and 0.10 µM, the median neurite changes were −31.7% and −69.4%, while count changed −2.0% and −11.6%. No two consecutive count readings met the 30% loss rule across the seven-dose grid, although two individual count measurements fell below it. Requiring 35% loss shifted the first sustained neurite signal to 0.10 µM. These are observed concentrations in this culture. Free concentration in the well and human brain exposure are unknown. [Tau retest](../../paper_watch/drug_screen/market/measured_hits.csv) · [EPA source and replicate data](../../paper_watch/drug_screen/neuronal_tolerance/README.md) · [Threshold sensitivity](case_sensitivity.csv)

The LEADe trial randomized 640 people with mild to moderate probable Alzheimer’s disease taking donepezil to atorvastatin 80 mg daily or placebo. At 72 weeks, neither coprimary endpoint showed clinical benefit (ADAS-Cog p = 0.26 and ADCS-CGIC p = 0.73). In the safety population, 56/314 assigned atorvastatin and 31/325 assigned placebo discontinued for an adverse event, an absolute excess of 8.3 per 100 (unadjusted Newcombe 95% CI 3.0 to 13.7). For repurposing to treat established Alzheimer’s, retain atorvastatin as a comparator for discordant tau, ATP and neuronal-structure measurements. Its cardiovascular indications concern a separate treatment decision. [Primary trial, Table 2](https://doi.org/10.1212/WNL.0b013e3181d6476a) · [Trial counts](clinical_source.json) · [Absolute difference](clinical.json)

![Measured concentration series for the named compounds and the response threshold](case_curves.png)

## What can be learned from four concentrations?

Supply four alternating anchors on a seven-concentration grid. Define a crossing as two adjacent concentrations with responses at or below a 30% reduction in neurite length per cell. Every adjacent pair includes an anchor. Starting at the lowest concentration, measure an intervening dose only when at least one of its two neighboring anchors meets the floor. Stop at the first qualifying pair. This identifies the first observed crossing exactly. A solitary low reading can still matter biologically, and a response between sampled concentrations remains unknown. [Study protocol](PROTOCOL.md) · [Exhaustive check on all 128 threshold patterns](score.py)

The four-anchor rule recovered the first measured crossing for every one of the 120 held-out compounds. It used 495 of 840 possible concentration measurements, saving 345 (41.1%) on this retrospective panel. If the question is only whether *any* crossing exists, the primary v17 forecast used 493 concentrations by choosing which informative dose to measure first. Log-dose linear interpolation used 492 under the same stopping rule. Savings count concentrations and assume comparable repeated assays. Turnaround, additional controls, wells and fixed plate costs were not measured. [Counts by policy](verification.csv) · [Every assay decision](assay_cost.csv)

### Use the rule for a new curve

Supply the four observed anchor responses as percent change, in ascending concentration order. This example uses rounded measured values for atorvastatin calcium. The first command returns the next required concentration, 0.03 µM. The second supplies that measurement and returns the first confirmed pair. For a new compound, repeat with each requested interior reading until the tool returns a decision. The tool covers this seven-dose grid and the study’s fixed threshold. [Decision tool](next_dose.py)

```sh
python research/dose_window/next_dose.py --anchors -16.64 -69.43 -93.35 -98.63
python research/dose_window/next_dose.py --anchors -16.64 -69.43 -93.35 -98.63 --reading 0.03 -31.70
```

## Forecasts on held-out scaffolds

Training used 72 compounds. The 120 evaluation compounds came from 14 scaffolds, with 87 in the largest group. Every compound contributed three withheld observations and four observed anchors. The candidate compounds and every member of their scaffolds were reserved. Both ALZ variants used the same original formulation and produced identical predictions within this study. The primary model missed the promotion rule. Error is in percentage points of neurite-length change. [All comparisons, equal-scaffold errors and paired intervals](comparison.csv) · [Predicted and observed dose responses](scored.csv)

| Method | Mean absolute error | Missed crossings | False crossings | Correct onset among observed crossings |
| --- | ---: | ---: | ---: | ---: |
| Development median | 11.207 | 6 | 0 | 0/6 |
| Lower anchor | 7.523 | 0 | 0 | 3/6 |
| Upper anchor | 7.890 | 0 | 6 | 3/6 |
| Linear interpolation in log dose | 6.070 | 0 | 0 | 4/6 |
| Shape-preserving cubic interpolation | 6.340 | 0 | 0 | 4/6 |
| Dose-specific ridge | 6.340 | 0 | 0 | 4/6 |
| ALZ v17 primary | 8.853 | 6 | 0 | 0/6 |
| ALZ v17 challenger | 8.853 | 6 | 0 | 0/6 |

Recover raw dose-level medians from the project’s pinned EPA cortical neurite and count snapshots. Require the same sample and seven matching doses for both endpoints. [Raw EPA source and sample audit](../../paper_watch/drug_screen/neuronal_tolerance/README.md)

## Reproduction

Run from the repository root with the reference CPU environment. Each variant used seeds 22 and 251 and 3,000 updates. The model conditions on the withheld dose and predicts from its two measured flanks. Baselines include a cubic interpolant using all four anchors. Replay reads model weights and checks the dose predictions before scoring. [Pinned ALZ settings](../patient_outcomes/formulation.json) · [Four fitted models and learning curves](fits/) · [Measured curves](curves.csv)

```sh
python -m pip install -r research/patient_outcomes/requirements.txt rdkit==2025.9.6 scipy==1.16.0 matplotlib==3.10.9
python research/verify_formulation.py --check-pypi
python research/dose_window/prepare.py
python research/dose_window/model.py freeze
python research/dose_window/score.py
python research/dose_window/cases.py
python research/dose_window/clinical.py
python research/dose_window/plot.py
python research/dose_window/recover.py --out /tmp/dose-rebuild
```

To refit in a separate checkout, run `python research/dose_window/model.py fit VARIANT SEED` with each combination of `primary` and `challenger` and seeds 22 and 251.
