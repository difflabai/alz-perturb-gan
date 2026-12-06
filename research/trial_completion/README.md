# Do more people finish a rivastigmine trial on the patch?

In the 24-week Chinese trial, 51/248 rivastigmine patch recipients and 60/253 capsule recipients left the study early. The difference was −3.15 per 100 people (95% CI −10.38 to +4.14). The patch helped more people reach their target dose. Its effect on trial completion remains uncertain.

## What happened in the trials

Both trials enrolled people with mild-to-moderate Alzheimer’s disease and used double-dummy masking. Target doses were 9.5 mg/24 h by patch and 6 mg twice daily by capsule. The FDA and Chinese registry give the primary reason for each study exit. The Chinese safety population, used for symptom counts, is slightly smaller than the randomized population. [FDA IDEAL review, p. 69](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2007/022083s000_MedR_P1.pdf#page=69) · [Chinese trial participant flow](https://clinicaltrials.gov/study/NCT01399125?tab=results)

In China, 88.5% on patch versus 58.4% on capsules maintained their target dose for at least four weeks. Dose reduction or interruption for adverse events occurred in 20.2% versus 35.1%. Gastrointestinal or appetite-related events led to discontinuation in 1.6% versus 4.4%, and application-site itching occurred in 27/247 versus 7/251. These outcomes support considering the patch when capsule tolerability limits titration. All-cause noncompletion and adverse-event exits both had wide intervals. [Chinese trial, dose attainment and tolerability](https://pmc.ncbi.nlm.nih.gov/articles/PMC6492844/)

The ADAS-Cog adjusted patch-minus-capsule difference was +0.1 points (95% CI −1.2 to +1.5). The upper bound exceeded the prespecified +1.25-point noninferiority margin. The per-protocol observed-case ADCS-ADL difference was −0.5 points (−2.7 to +1.7). Whether improved dose attainment protects cognition or everyday function as well remains uncertain in this population. [Chinese trial, efficacy results](https://pmc.ncbi.nlm.nih.gov/articles/PMC6492844/)

The table counts people. Differences are patch minus capsules per 100 participants with pointwise Newcombe 95% intervals. Each person who left early has one primary exit reason.

| Trial | Outcome | Patch | Capsules | Difference per 100 (95% CI) |
|---|---|---:|---:|---:|
| IDEAL, 24 weeks | Left study early | 64/293 | 63/297 | +0.63 (−6.00 to +7.26) |
| IDEAL, 24 weeks | Adverse-event exit | 28/293 | 24/297 | +1.48 (−3.17 to +6.16) |
| IDEAL, 24 weeks | Other exit | 36/293 | 39/297 | −0.84 (−6.26 to +4.59) |
| China, 24 weeks | Left study early | 51/248 | 60/253 | −3.15 (−10.38 to +4.14) |
| China, 24 weeks | Adverse-event exit | 32/248 | 30/253 | +1.05 (−4.78 to +6.90) |
| China, 24 weeks | Other exit | 19/248 | 30/253 | −4.20 (−9.50 to +1.06) |

## Can the model predict a difference in completion?

We fitted the same conditional generator to two representations of the published source counts. One training row describes one outcome. In the second representation a row holds the fractions who completed the study, exited for an adverse event or exited for another reason in a group of 16. Circular windows through four permutations give each source participant the same weight. These overlapping windows add no new participants. Each generated row is projected onto the set of three nonnegative probabilities summing to one. The soft readout averages those probabilities. The hard readout counts which category is largest on each draw. [Protocol fixed before fitting](PROTOCOL.md) · [Source counts](source.csv)

All forecasts used only the source trial. The two empirical comparators estimate a probability for each class from the observed participants, either within each arm or pooling the arms. Each uses a half-count per class. The primary comparison required lower external error in the between-arm difference in all-cause exit and a paired 95% interval entirely below zero for the change in three-category log loss against all three specified comparators. We gave the two arms equal weight in the loss. The intervals condition on the frozen forecasts and the participants in each external trial. Trial selection and previously reported observations make this a retrospective test. [Frozen probabilities](forecasts.csv) · [All paired intervals](comparisons.csv)

The external study here is China, 24 weeks. The observed difference was −3.15 exits per 100. Lower error and log loss indicate better forecasts.

| Source-only prediction | Predicted difference per 100 | External difference error, points | External log loss |
|---|---:|---:|---:|
| Group of 16, soft | +0.0001 | 3.1510 | 0.69006 |
| Individual, hard | +0.0000 | 3.1509 | 0.69095 |
| Individual, soft | −0.0017 | 3.1492 | 0.69114 |
| Observed source arms | +0.6308 | 3.7817 | 0.68988 |
| Pooled source | +0.0000 | 3.1509 | 0.69060 |

The grouped model missed the prespecified comparison. Its change in log loss relative to observed source-arm frequencies was +0.00018 (paired 95% CI -0.00265 to +0.00301). Averaged across source arms, classes and the two seeds, the absolute source probability error was 0.49 percentage points for grouped soft predictions and 0.51 for individual hard classifications. Primary and alternative transport settings gave the same forecasts in this experiment. [Source diagnostics](source_diagnostics.csv) · [External scores](scores.csv)

## Why the earlier binary model gave equal event counts

In the earlier treatment-delivery analysis, changing the arm label moved continuous scores but never changed the binary event classification in 32,768 matched pairs. Here we compared the midpoint’s distance from zero with half the shift induced by changing the label. Even the smallest excess of distance over half-shift across all pairs was 0.490 on the model score scale. A linear soft readout clipped to [0, 1] predicted a −0.50 per 100 difference for nausea, against a source difference of −15.91 and a replication difference of −4.65. The older hard readout predicted zero. [Earlier analysis](../regimen_delivery/README.md) · [Distances to threshold](prior_margins.csv) · [All binary readouts](prior_scores.csv)

## Reproduce

Eight source fits use ParticleGAN 0.16.2 and the ALZ Unified v17 formulation. Each fit runs 3,000 updates, with matched draws from two arms and 4,096 draws per arm. The seeds are 22 and 251. Receipts contain source and input hashes, model versions, learning curves at three training durations, and draw diagnostics. [Shared study environment](../clinical_response_replication/README.md) · [Formulation](../patient_outcomes/formulation.json) · [Fitted weights and receipts](fits)

```sh
python research/verify_formulation.py --check-pypi
python research/trial_completion/test_model.py
python research/trial_completion/analyze.py freeze
python research/trial_completion/analyze.py score
python research/trial_completion/prior_readout.py
```

Refit the grouped primary model at seed 22 with `python research/trial_completion/model.py group16 primary 22`.
