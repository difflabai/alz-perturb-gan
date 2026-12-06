# Does early donepezil treatment prevent sustained progression from amnestic MCI?

The ADCS trial compared daily donepezil (target 10 mg), vitamin E (2,000 IU) and placebo for three years. Donepezil reduced the number of documented Alzheimer’s diagnoses in the first year. By three years the difference had narrowed. The trial’s primary time-to-event analysis found a hazard ratio of 0.80 for donepezil versus placebo (95% CI 0.57 to 1.13) and 1.02 for vitamin E (0.74 to 1.41). These data give little basis for using either treatment to prevent sustained progression in people with amnestic mild cognitive impairment (MCI). [Petersen et al.](https://doi.org/10.1056/NEJMoa050151)

| Documented outcome | Placebo (259 randomized) | Donepezil (253) | Vitamin E (257) |
|---|---:|---:|---:|
| Diagnosed with Alzheimer’s disease through month 12 | 38 | 16 | 33 |
| Additional diagnoses recorded after month 12 through month 36 | 35 | 47 | 43 |
| Total diagnoses through month 36 | 73 | 63 | 76 |
| Stopped double-blind treatment | 66 | 92 | 72 |

The crude donepezil benefit fell from 83.5 to 32.8 fewer diagnoses per 1,000 randomized participants. At month 36 the unadjusted interval ranged from 43.7 more to 108.7 fewer. There were 109 additional double-blind treatment discontinuations per 1,000 (29 to 187 more). They had various causes. Diarrhea was reported in 16.7% on donepezil, 10.2% on vitamin E and 6.6% on placebo. The original trial explicitly handled censoring in its primary analysis. Counting documented diagnoses retains original randomized denominators and cannot recover diagnoses after loss of follow-up. The two time windows share people, and the additional diagnoses after month 12 do not estimate a causal late hazard. [Trial report, Tables 1–3 and adverse events](https://doi.org/10.1056/NEJMoa050151) · [Calculated contrasts](direct_effects.csv)

InDDEx provides context from a different cholinesterase inhibitor. In 1,018 people with MCI, an Alzheimer’s diagnosis developed in 17.3% assigned rivastigmine and 21.4% assigned placebo, HR 0.85 (0.64 to 1.12). Neither experiment establishes preservation of everyday independence by treating amnestic MCI with these regimens. [InDDEx trial](https://pubmed.ncbi.nlm.nih.gov/17509485/)

## Can the source outcome select treatment?

At the illustrative requirement of five fewer documented diagnoses per 100 treated, the empirical first-year result selected donepezil. Its three-year point estimate fell below that requirement. Both ParticleGAN variants gave identical arm probabilities within each variant and selected placebo. The observed early arm differences were present in the model inputs. A control choice in this setting provides little evidence that the model learned which prevention effects endure.

| Source rule | Selected option at the stated threshold | Target benefit per 1,000 vs uniform control | Benefit after illustrative burden per 1,000 (simultaneous 95% bounds) |
|---|---|---:|---:|
| Empirical source rates | Donepezil | +32.8 | -17.2 (-152.9 to +117.3) |
| ParticleGAN primary | Placebo | +0.0 | +0.0 (+0.0 to +0.0) |
| ParticleGAN challenger | Placebo | +0.0 | +0.0 (+0.0 to +0.0) |
| Half the source difference | Placebo | +0.0 | +0.0 (+0.0 to +0.0) |
| No added benefit | Placebo | +0.0 | +0.0 (+0.0 to +0.0) |
| Uniform placebo | Placebo | +0.0 | +0.0 (+0.0 to +0.0) |
| Uniform donepezil | Donepezil | +32.8 | -17.2 (-152.9 to +117.3) |
| Uniform vitamin e | Vitamin E | -13.9 | -63.9 (-201.8 to +74.4) |

Benefit is a prevented documented diagnosis on the target endpoint. An exact zero in the table means both rules assign everyone identically. The burden is an illustrative preference per daily active regimen. The confidence bounds use a simultaneous family of exact binomial intervals for target arm risks. They can be much wider than the single unadjusted contrasts above. The estimates apply to treatment assignment in the randomized populations. [All threshold results](policy_values.csv) · [Direct comparisons against each uniform treatment](uniform_comparisons.csv) · [Absolute forecast errors by option](effect_transfer.csv)

The primary model assigned 10.2% to every source arm. The recorded 12-month risks were 14.7% on placebo, 6.3% on donepezil and 12.8% on vitamin E. [Source estimates](source_estimates.csv) · [Fit records](fits)

**Exploratory readout check.** After seeing the frozen choices, we rescaled each continuous draw from the −1/+1 encoding to the event-probability scale, clipped to [0, 1] and averaged. The primary model then estimated an advantage of 2.4 fewer diagnoses per 1,000 for donepezil over placebo. The recorded first-year advantage was 83.5 per 1,000. Both variants still chose control at the stated threshold. [Readout results](readout.csv)

## Reproduce

The two variants use released ParticleGAN 0.16.2, the shared ALZ Unified v17 formulation, seeds 22 and 251, 3,000 updates per fit and 4,096 draws per seed and condition. Each fit uses only the earlier or proxy event counts. A source arm’s binary outcomes are fully summarized by its events and denominator. The model receives no additional person-level predictors. This analysis was designed retrospectively with the published trial results available. [Protocol](PROTOCOL.md) · [Source counts](development.csv) · [Target counts](evaluation.csv) · [Model configuration](../patient_outcomes/formulation.json)

From the repository root, the integrated replay loads the four trained checkpoints and regenerates eight result files. A fresh fit in a separate checkout uses `python -B research/clinical_decision_transfer/train.py fit primary 22` with single-threaded BLAS.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
python -B research/replay_treatment.py
```
