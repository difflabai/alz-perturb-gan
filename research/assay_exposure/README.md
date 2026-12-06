# Does bexarotene merit a neuronal function retest?

Deprioritize oral bexarotene for an Alzheimer’s functional screen at 2 µM. Its position of 35 among 460 marketed entries gives a misleading impression of precision. Its joint amyloid-and-survival score was zero, tied across positions 28–460. None of its five structural neighbors met all three assay criteria. The model predicted Aβ42 at 89% of vehicle against an 80% cutoff. Bexarotene itself had no measured outcome in this screen. [Identity-reviewed catalog](../../paper_watch/drug_screen/amyloid_model/identity_checked_market.csv) · [Rank and exposure calculation](case.json)

In a randomized pharmacology study of 12 healthy APOE ε3/ε3 adults, six received bexarotene. The quantifiable CSF peaks were about 20 nM, one hundredth of the nominal screen concentration. More than 95% of CSF samples were below the study’s detection threshold. CSF apoE rose about 25%, while Aβ kinetics did not differ significantly. The 100-fold comparison describes two compartments. The concentration required for bexarotene to preserve synapses, its unbound concentration in neuronal culture and its concentration at a synapse in a person with Alzheimer’s remain unknown. [Human CSF pharmacology](https://doi.org/10.1016/j.trci.2016.06.001)

BEAT AD randomized 16 people to bexarotene and four to placebo for four weeks. The primary PET difference was −0.052 SUVR (95% CI −0.133 to 0.030). Daily function differed by +4.56 ADCS-ADL points (−1.98 to 11.10). The PET difference in APOE4 noncarriers was −0.145 (−0.232 to −0.057), from just four treated and three placebo participants. Across the study, which included a subsequent open-label period, 15 of 20 had triglycerides above 200 mg/dL. The brief trial and lipid effects give little support for pursuing chronic oral treatment on this screen. A result that would change the laboratory decision is replicated synapse and electrical-function preservation in independent human neuronal donors at measured, brain-relevant free exposure. [BEAT AD, Tables 2–3 and adverse events](https://pmc.ncbi.nlm.nih.gov/articles/PMC4731943/)

## How much does the assay prediction narrow the choice?

With each compound held out of error calibration in turn, both Unified v17 and ridge deferred all 22 concentrations across four pathway-selected compounds at the 30% synapse-rescue threshold. The raw MAP2 proxy made one favorable call, which was correct. At nominal 80% coverage using all four calibration compounds, the v17 radius is 40.35 percentage points of synapse rescue. Ridge gives 40.14. Bexarotene lacks the matched MAP2 measurement required for either prediction. Direct synapse measurement remains necessary. [Decisions by dose](decisions.csv) · [All methods](validation.csv) · [Interval radii](radii.csv)

## Reproduce the comparison

The original functional forecasts used ParticleGAN 0.16.2 and the ALZ Unified v17 formulation, with two configurations and two seeds. This analysis reuses those frozen fits and keeps the same assay cutoffs. All doses of a compound contribute one calibration score, its largest absolute error. The reserved panel is small and chemically selected. At nominal 90% coverage the finite-sample rank exceeds the number of available compounds, giving an unbounded interval. Nine exchangeable calibration compounds would be the minimum for a finite 90% interval by this rule. A larger sample alone cannot resolve differences between assays or establish coverage in another population. [Analysis protocol](PROTOCOL.md) · [ALZ formulation](../patient_outcomes/formulation.json) · [Conformal method](https://arxiv.org/abs/1604.04173)

From the repository root, the following commands regenerate model forecasts from the original weights, check decisions, and calculate the exposure comparisons. The project-wide replay also checks these outputs against their recorded hashes. [Numeric source values](measurements.json) · [Replay](../replay_treatment.py)

```sh
python -m pip install -r research/patient_outcomes/requirements.txt
python research/verify_formulation.py --check-pypi
python research/functional_transfer/reproduce.py
python research/assay_exposure/calibrate.py
python research/assay_exposure/exposure.py
```
