# Which Alzheimer’s treatment effects carried into another trial?

**Slowing decline.** In CLARITY AD, people with early symptomatic Alzheimer’s and confirmed amyloid had an average 0.45-point advantage on the Clinical Dementia Rating Sum of Boxes at 18 months with lecanemab (95% CI 0.23–0.67). The daily-function scale favoured treatment by 2.0 points (1.2–2.8). Amyloid-related edema or effusion occurred in 12.6% versus 1.7%. These findings address the pace of decline and the cost in adverse effects. Individual preservation of independence remains an open outcome. [CLARITY AD](https://doi.org/10.1056/NEJMoa2212948)

**Treating agitation.** Fixed-dose brexpiprazole trials found short-term symptom relief. In the Japanese trial at 2 mg, 24/149 experienced somnolence versus 3/149 on placebo, and 38/149 versus 25/149 stopped treatment for an adverse event. In a separate 12-week flexible-dose study, trial 284, the adjusted agitation difference was −2.34 points on the Cohen-Mansfield Agitation Inventory (95% CI −5.49 to +0.82). The registry lists adverse events as the reason for study exit in 9/133 versus 2/137 randomized participants (132 and 137 received treatment). The absolute difference was +5.31 percentage points (unadjusted 95% CI +0.43 to +11.00). Dose strategy and study population matter to the interpretation of both relief and tolerability. [Fixed-dose studies and daily function](../agitation_tolerability/README.md) · [Flexible-dose trial report](https://pubmed.ncbi.nlm.nih.gov/31708380/) · [Trial 284 participant flow and results](https://clinicaltrials.gov/study/NCT01922258?tab=results)

**Formulation and dose.** In a Chinese rivastigmine trial, nausea was reported by 20/247 patch users versus 32/251 capsule users. Itching occurred in 27/247 versus 7/251. In a separate donepezil trial, rapid escalation to 10 mg was associated with 26/157 adverse-event discontinuations versus 9/154 at 5 mg. These measured outcomes give clinicians and families specific trade-offs to discuss. [Rivastigmine formulation trial](../regimen_decisions/README.md) · [Donepezil dose comparisons](../clinical_events/README.md)

## Forecasts tested in Alzheimer’s

Each entry is an active-minus-comparator risk difference in percentage points. The adjusted ParticleGAN learned one multiplier using only trials from the other two diseases. Observed target intervals are unadjusted 95% intervals for the difference of two proportions. Each row represents a treatment decision with its own endpoint and comparator.

| Target outcome | Earlier trial | Adjusted ParticleGAN | Observed target (95% CI) |
| --- | ---: | ---: | ---: |
| Donepezil adverse-event stops | +5.67 | +2.22 | +10.72 (+3.72 to +17.86) |
| Rivastigmine patch nausea | −15.91 | −7.31 | −4.65 (−10.12 to +0.77) |
| Brexpiprazole adverse-event stops | +1.00 | +0.62 | +8.72 (−0.57 to +17.87) |

In trial 284 the learned model forecast +0.62 points for adverse-event stops and the earlier trial frequencies forecast +1.00. The observed +5.31 points exceeded both. These additional trial comparisons were exploratory and scored after the primary panel. [Trial-level forecasts and intervals](predictions.csv) · [Additional trial results](application_scores.csv)

## What carried across diseases

We compared 11 primary treatment questions across 10 source-trial families. HORIZON contributed two questions. Within each disease its two outcomes share one source-family weight. Each disease contributes equally to the overall score. For each held-out disease, the two others supplied the outcomes used to fit a multiplier between zero and one on the source trial difference or the ParticleGAN difference. A fixed half-source forecast and a zero-difference forecast provided simple benchmarks. All predictions are active minus comparator event risk. The evaluation metric is error in percentage points, independent of whether the event is desirable. It does not pool clinical benefits across diseases.

| Forecast | Alzheimer’s error | Osteoporosis error | COPD error | Overall error |
| --- | ---: | ---: | ---: | ---: |
| Earlier trial arm frequencies | 8.01 | 4.54 | 8.26 | 6.94 |
| No treatment difference | 8.03 | 7.46 | 2.58 | 6.02 |
| Half the earlier trial difference | 6.47 | 2.17 | 4.39 | 4.34 |
| ParticleGAN, unadjusted | 8.30 | 5.22 | 8.68 | 7.40 |
| Trial frequencies, learned multiplier | 6.35 | 4.72 | 5.20 | 5.42 |
| ParticleGAN, learned multiplier | 6.42 | 4.70 | 5.19 | 5.44 |

The adjusted ParticleGAN improved overall error from 7.40 to 5.44 points. Applying the same method to trial counts gave 5.42. Half the earlier effect averaged 4.34 and beat the learned ParticleGAN in osteoporosis and COPD. The learned rule missed its prespecified requirement to outperform raw and half-source effects in every disease. Across the 11 primary comparisons, the target trial’s entire 95% interval favoured the learned estimate over raw trial frequencies once (rivastigmine nausea), favoured raw frequencies once (romosozumab cardiovascular events), and left nine unresolved.

Removing the treatment-start outcome reduced the overall mean errors for zero and half-source forecasts to 4.00 and 4.01 points, with the learned ParticleGAN at 4.28. The preferred practical benchmark depends on the enrolled trials and outcomes. The sample is small, and target estimates include sampling and ascertainment error. The score cannot supply a universal correction or identify which patient should receive treatment. [All errors and RMSE](accuracy.csv) · [Comparison-specific uncertainty](predictions.csv) · [Source-family removal sensitivity](stability.csv)

The four prespecified sensitivity comparisons were excluded from learning. After the main comparison we also applied the saved, disease-held-out predictions to trial 284, BRIDGE and TRIBUTE. All three were already public. Their observed intervals left the adjusted ParticleGAN versus raw trial comparison unresolved. Study exits, pneumonia reporting and dose regimens differ as described in the disease reports. [Additional trial counts and citations](applications.csv) · [Additional trial errors](application_scores.csv)

## Reproduction

The input panel pins a public commit for each disease. From the repository root, these commands verify the published counts and all scores. The assembly step retrieves the original tables, exact ALZ formulation and both enriched seeds from each pinned revision. Pass repeated `--checkout DISEASE PATH` arguments to use local clones with those commits available. The two scoring commands work offline on the committed panel. All source fits use ParticleGAN 0.16.2, ALZ Unified v17, seeds 22 and 251, and 3,000 updates. [Protocol](PROTOCOL.md) · [Trial selection](studies.csv) · [Pinned revisions](revisions.csv) · [Assembled panel](panel.csv)

```sh
study=research/replication_priorities/treatment_forecasts
python3 -B "$study/assemble.py"
python3 -B "$study/evaluate.py"
python3 -B "$study/applications.py"
```

## Prospective result check on 7 December 2026

The TRAILBLAZER-ALZ 7 registry has no posted results for the 52-week CDR-SB forecast. It lists recruitment and estimated primary completion in August 2028. We found no matching randomized result. [Registry](https://clinicaltrials.gov/study/NCT07589595) · [Frozen forecast](../prospective/README.md)
