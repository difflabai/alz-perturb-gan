# Does amyloid removal predict cognitive and functional benefit for a new antibody?

Both GRADUATE trials enrolled people with early symptomatic Alzheimer’s disease and confirmed amyloid. Over 116 weeks, gantenerumab lowered amyloid by 66.44 and 56.46 Centiloids more than placebo. CDR-SB worsening was 0.31 points less in GRADUATE I (95% CI −0.05 to 0.66 points less) and 0.19 less in GRADUATE II (−0.17 to 0.55). Both intervals include no benefit. The drug also required repeated injections and MRI monitoring. Among treated participants, 24.9% experienced amyloid-related imaging abnormalities with edema and 5.0% experienced symptomatic edema. [Phase 3 trial report](https://doi.org/10.1056/NEJMoa2304430)

Daily function also declined. The between-arm differences on the ADCS-ADL total were 1.11 points (95% CI −0.48 to 2.70) in NCT03444870 and 0.82 (−0.70 to 2.34) in NCT03443973, favoring gantenerumab at the point estimates. These secondary comparisons provide little precision about preserved independence. For a new antibody, obtaining a plaque-lowering result still leaves cognition, function and harms to be established at the proposed exposure. [First trial registry](https://clinicaltrials.gov/study/NCT03444870?tab=results) · [Second trial registry](https://clinicaltrials.gov/study/NCT03443973?tab=results)

## Forecasts for drugs held out of training

The historical median predicted a 0.39-point benefit in both trials and had the lowest external error. The primary neural fit reversed the observed ordering between the two trials. Neither trial established that this antibody preserved cognition or daily function. Two trials of one antibody provide limited information about a new mechanism.

Forecasts and observations below use CDR-SB points of reduced worsening. Positive values favor treatment.

| Trial | SUVR reduction | Primary model | Observed | Outside source range |
| --- | ---: | ---: | ---: | --- |
| GRADUATE I | 0.44 | 0.39 | 0.31 | No |
| GRADUATE II | 0.38 | 0.45 | 0.19 | No |

Ten comparisons covering five other antibodies supplied one fixed dose per trial. The source’s forest plot gives paired treatment effects and timing. Lower standardized uptake value ratio (SUVR) and less CDR-SB worsening are oriented as positive. SUVR varies with tracer and analysis. The Centiloid figures above describe the external trials and are not model inputs. Several development PET substudies were much smaller than the corresponding efficacy populations. The bapineuzumab trials paired 71-week PET with 78-week CDR-SB, and the two external trials followed participants for longer than the development studies. A 0.5-point contrast here is an analysis benchmark for a group mean. It cannot quantify a patient’s chance of noticing a change. [Ren et al., Figure 1](https://doi.org/10.57264/cer-2025-0095)

| Method | Source error, holding out each drug | External error |
| --- | ---: | ---: |
| No effect | 0.399 | 0.250 |
| Median drug effect | 0.256 | 0.140 |
| Regression through zero | 0.250 | 0.216 |
| Ridge regression | 0.322 | 0.188 |
| Nearest measured biomarker | 0.387 | 0.200 |
| ParticleGAN primary | — | 0.172 |
| ParticleGAN challenger | — | 0.172 |

Errors are mean absolute errors in CDR-SB points of reduced worsening, with equal weight per drug. Source cross-validation was specified for the five classical methods. The external test includes both prespecified ParticleGAN settings. Their seed-matched forecasts were identical here, so the agreement adds no independent evidence. The protocol predates fitting, and the numerical forecasts were committed before scoring. The trial outcomes were already public at study design. [Protocol](PROTOCOL.md) · [Frozen forecast commit](https://github.com/difflabai/alz-perturb-gan/commit/251e1226af6b203b15f33d98368f9b960103a0ab) · [Scores and screening benchmarks](scored.csv) · [Training curves](fits/)

## Reproduce

From the repository root, install the [pinned dependencies](../patient_outcomes/requirements.txt) and run the following commands.

```sh
python -B research/clinical_surrogates/study.py freeze
python -B research/clinical_surrogates/score.py
```

The first command reconstructs the treatment contrasts and classical comparisons and replays all four checkpoints using the biomarker input alone. The second opens the [held-out clinical results](observed.csv). To retrain, run `python study.py prepare` and then `python study.py fit VARIANT SEED` from this study directory for each combination of `primary` or `challenger` with seed 22 or 251. All four fits use the ALZ `unified_v17` formulation, ParticleGAN 0.16.2 and 3,000 updates. Each seed contributes the median clinical outcome of the 64 nearest biomarker values among 512 generated pairs. Two seeds do not increase the number of independent trials. [Formulation](../patient_outcomes/formulation.json) · [Shared conditional model](../functional_transfer/forecast.py)
