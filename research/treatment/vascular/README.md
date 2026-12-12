# Does the rilapladib result point to a treatment mechanism?

**Keep the circulating enzyme hypothesis open. Drop local PLA2G7 RNA as a reason to pursue it.** A fixed [CellGemma, ParticleGAN and neuronal ranking](../transfer/README.md) retrieved rilapladib. Chemical fingerprints did too. In a [24-week trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC5975052/) in possible Alzheimer’s disease with vascular abnormalities on imaging, one executive function and working memory comparison favored treatment. The amyloid endpoint missed. There is no demonstrated gain in everyday independence. Seven people withdrew for adverse events on active treatment versus two on placebo. [Clinical details](../trial_effects/README.md)

The authors proposed an effect outside the brain. Our work tests a narrower question. Does high brain expression of the gene encoding the inhibited enzyme, Lp-PLA₂, accompany weaker vascular gene expression or faster memory loss? We found little evidence for this. A different microglial signal deserves independent testing.

In a [separate immunization study](immunization/README.md), the three microglial markers of earlier memory loss showed little association with residual plaque in 13 treated brains. The direction to intervene remains unresolved.

![The three-gene mean tracks earlier memory loss more strongly than PLA2G7 or ParticleGAN. Accounting for pathology weakens the association.](memory.png)

## Three chances for the hypothesis to fail

1. **Local vascular link.** In [215 PsychAD donors](receipt.json) with both cell types, more microglial PLA2G7 had little relationship to a six-gene index of endothelial junction and transport RNA. Adjusted r was −0.048 (95% bootstrap interval −0.190 to +0.094) against a prespecified threshold of −0.15 with an upper limit below zero. The junction subset pointed the other way. Endothelial ABCB1 was modestly lower in cases, −0.053 (−0.143 to +0.041). In Seattle the combined correlations were −0.19 in 55 frontal and −0.04 in 35 temporal samples, both uncertain. RNA cannot establish barrier leakage. [Plan](PROTOCOL.md) · [Associations](association.csv) · [Detection and expression](expression.csv) · [Seattle vascular comparison](sea_vascular.csv)
2. **Specificity to the enzyme.** Unadjusted case differences repeated in [346 additional PsychAD donors](HOLDOUT.md), then shrank substantially under adjustment. The oldest stratum gave little indication of an increase. Higher RNA could reflect which cell states were present, differences in sampling, age or disease. Adjustment for cell state can also remove part of the disease process. [All 12 genes](replicate.csv) · [Age checks](age.csv) · [Age plan](AGE.md)
3. **Cognition over time.** In [Seattle](SEATTLE.md), higher frontal PLA2G7 did not track faster earlier memory loss. Adjusted r was +0.038 (−0.218 to +0.277) and the temporal direction was also positive. The study included people with and without dementia. These measurements were made at death, after cognitive testing. They cannot anticipate future decline in living patients. [Visits](sea_quality.csv) · [Memory and executive function](sea_slopes.csv) · [Dementia comparisons](sea_cognition.csv)

| Microglial PLA2G7, case minus control | Paired, 111 cases and 104 controls | Additional, 203 cases and 143 controls |
|---|---:|---:|
| Raw | +0.141 | +0.086 |
| Age, sex, cell count and RNA depth | +0.045 | +0.037 |
| Also accounting for lipid and homeostatic states | +0.004 | −0.006 |
| Raw in those 80 or older | +0.028 | −0.018 |

Expression is log(1 + counts per 10,000), aggregated once per donor. The added stratum comes from the same study and has fewer sampled endothelial cells. [PsychAD](https://www.nature.com/articles/s41586-025-09573-z) and [SEA-AD](https://www.nature.com/articles/s41593-024-01774-5) differ in recruitment, age and tissue. No individual cross-study key was available.

## What the networks learned

All fits use ParticleGAN 0.18.0 and the [ALZ Unified v17 settings](../formulation.json). Cells, simulated observations and model seeds add no people. The frozen task thresholds were missed.

| Test | Separate models, final step | Comparison |
|---|---:|---:|
| [Predict paired endothelial RNA](paired_error.csv), squared error in held donors | 0.02391 | Linear ridge on microglial components 0.02020, covariates 0.03462 |
| [Predict additional-donor PLA2G7](forecast_error.csv), measured +0.086 | +0.134 | Empirical projection +0.137, direct +0.141 |
| Same test across 12 genes, mean squared error | 0.00586 | Empirical projection 0.00545 |
| [Seattle frontal memory slope](sea_slopes.csv), adjusted r | −0.125 | Direct −0.130, three-gene mean −0.409 |
| Seattle frontal executive slope, adjusted r | −0.352 | Direct −0.360 |

The original [12-gene forecasts](forecast.csv) were committed before examining the additional stratum or the Seattle relationships. The model came close to the observed contrast on one gene but missed the required 10% gain over every baseline on both errors.

One intermediate **joint** model stood out in a secondary check. Its frontal memory correlation of −0.418 at 1,500 steps became **+0.157** at 3,000. The intermediate vector before normalization was only 0.055% as long as the direct case contrast. Leaving out one training fold at a time gave correlations from −0.239 to −0.076. A normalized direction can look informative even after most of the modeled group difference has disappeared. Retain the failed final test. [Seed and fold checks](stability.csv)

## A better measurement question

The unweighted mean of **GPNMB, LPL and MYO1E** tracked earlier memory loss. These genes were fixed as [microglial lipid-state markers](HOLDOUT.md) before Seattle. Their association became the focus **after** seeing the scores. There were 532 visits in 66 people for frontal cortex and 545 visits in 68 for temporal cortex. The two samples share 65 people. The cell annotation includes perivascular macrophages.

* The adjusted associations were −0.409 and −0.374. Omitting one donor at a time kept both negative. GPNMB alone gave −0.425 and −0.397. Using simple slopes from the visit scores gave −0.333 and −0.371 for the three-gene mean. In executive function the frontal and temporal results differed (−0.283 and −0.032).
* After adding the level of Alzheimer pathology, memory correlations fell to −0.240 (−0.483 to +0.044) and −0.260 (−0.517 to +0.031). Adding APOE4 and education gave −0.275 and −0.300. Including clinical dementia as well gave −0.102 and −0.163. These adjustments do not identify a causal pathway. [Sensitivity analysis](sensitivity.csv)
* In a 48-comparison residual shuffle using 65 people, the three-gene mean had maximum-statistic P values of 0.034 and 0.040. The unstable intermediate joint model had 0.023 in frontal cortex. This exploratory check cannot account for all prior choices. [Family of tests](selection.csv)
* Adding the mean reduced leave-one-person-out memory slope squared error by 14% and 9% against base covariates, or 7% and 6% versus the training mean. Once the base model included pathology, the gains were just 2% in both regions. The separate ParticleGAN score did not improve that comparison. These estimates reuse the sample where the association was selected. [Errors](memory_error.csv) · [Follow-up plan](ROBUSTNESS.md)

**Do not infer that lowering GPNMB would help.** A compensatory response can be strongest where damage is greatest. In a [mouse tauopathy study](https://www.nature.com/articles/s41593-026-02317-w), microglial GPNMB deficiency aggravated cognitive impairment. A [CSF study](https://pubmed.ncbi.nlm.nih.gov/33947460/) also found poor separation of Alzheimer’s disease from neurological controls. Establish whether a living-patient measure adds information beyond existing pathology measures in a separate cohort before giving this signal treatment weight.

For rilapladib, prioritize an actual randomized comparison with plasma enzyme activity, vascular imaging, cognition, everyday function and withdrawals. A proposed mechanism that begins outside the brain cannot be ruled out by local RNA. [What to share](share.md) · [Replay](REPLAY.md) · [Treatment decisions](../README.md)
