# What changed in human microglia?

**CLEC5A RNA appeared in a larger fraction of nuclei in the Alzheimer group.** Among nuclei with a detection, average log expression was almost unchanged. For a future drug study, keep detection frequency as a descriptive readout alongside neuronal survival and function. Lowering it alone would give us no reason to advance a medicine.

![In SEA-AD the Low group has the highest detection. In PsychAD the difference between Alzheimer and control donors remains positive under four detection checks.](results/marker.svg)

## Does the finding survive a second dataset?

We counted molecules in the public [PsychAD MSSM extract](https://cellxgene.cziscience.com/collections/84ce6837-548d-4a1f-919f-0bc0d9a3952f). It contains 64,816 microglial nuclei from dorsolateral prefrontal cortex, capped at 128 per donor. We gave each donor the same weight. The primary measure was the mean across nuclei of log(1 + CLEC5A count × 10,000 / all recorded counts), then the mean across people. The diagnosis groups contained 325 Alzheimer, 260 control and 34 Lewy body dementia donors.

| PsychAD comparison | First group | Second group | Difference and 95% interval |
|---|---:|---:|---:|
| Alzheimer vs control, mean log expression | 0.1767 | 0.1039 | +0.0727 (0.0533 to 0.0925) |
| Same comparison in 223 sex and depth matched pairs | 0.1741 | 0.1042 | +0.0698 (0.0480 to 0.0916) |
| Alzheimer vs Lewy | 0.1767 | 0.0848 | +0.0919 (0.0601 to 0.1213) |
| Lewy vs control | 0.0848 | 0.1039 | −0.0192 (−0.0488 to 0.0132) |

The Alzheimer difference remained positive for women, men, donors with at least 20 nuclei, and after removing any single donor. The smaller Lewy comparison is informative about this dataset. It cannot establish general disease specificity, timing, diagnostic performance or a treatment effect. The intervals use 20,000 bootstrap draws of donors or complete pairs, conditional on the observed cohort and the matching. They are pointwise. They leave systematic biases unresolved.

## Which part of the measurement changed?

| Detection check | Alzheimer | Control | Difference in percentage points and 95% interval |
|---|---:|---:|---:|
| At least one count | 12.76% | 7.50% | +5.26 (3.89 to 6.66) |
| Same threshold in 223 matched pairs | 12.44% | 7.53% | +4.91 (3.38 to 6.42) |
| At least two counts | 4.56% | 2.53% | +2.03 (1.34 to 2.71) |
| Expected after drawing 500 recorded molecules per nucleus | 2.06% | 1.21% | +0.85 (0.61 to 1.09) |

Mean log expression is the product of detection frequency and the mean positive reading, using the same donor weights in both terms. The positive readings averaged **1.385 vs 1.386**. The frequency contribution to the gap was +0.07287 and the intensity contribution was −0.00016. Those are arithmetic components. A zero can mean missing a rare transcript. We cannot tell how many cells actually switched expression on.

A second implementation read the sparse rows directly by Ensembl ID and original disease label. The group means matched the first analysis exactly. We then chose 100 other genes with similar detection and expression in 130 controls. Comparing Alzheimer donors with the other 130 controls, CLEC5A had the largest increase of the 101 genes. Its increase exceeded the panel average by **4.97 percentage points** (3.13 to 6.71). This checks for a broad change in recovery. The panel can itself respond to disease. We chose this follow-up after seeing the main contrast.

## Does the signal track pathology?

| SEA-AD stage | Donors | Nuclei | Mean detection | Mean log expression |
|---|---:|---:|---:|---:|
| Not AD | 4 | 1,583 | 7.78% | 0.297 |
| Low | 5 | 3,293 | 26.04% | 1.058 |
| Intermediate | 9 | 4,288 | 16.36% | 0.700 |
| High | 19 | 7,868 | 17.63% | 0.717 |

**The Low group had the highest average.** Among the 37 development donors the High minus Not AD contrast was +0.419 (0.164 to 0.697). Only four people contributed to the reference group. Of the 76 possible High and Not AD donor pairs, 63 went in the positive direction. Pairs share donors. The one pair in the historical calibration check went the other way, at −0.248. A descriptive split using the six recorded subtypes attributed +0.004 of the contrast to differences in proportions and +0.415 to differences within subtypes. The labels themselves can depend on expression.

[SEA-AD](https://brain-map.org/consortia/sea-ad) used middle temporal gyrus pathology groups, microglia and perivascular macrophages, and a 2,000-gene panel for normalization. PsychAD used diagnosis and all 34,176 measured genes. Different brain regions, definitions and denominators preclude comparing effect sizes directly. There is no donor crosswalk between studies. These postmortem observations can reflect age, collection, illness severity, cell composition, medication or unmeasured technical differences. They cannot establish that suppressing or stimulating [CLEC5A](https://www.ncbi.nlm.nih.gov/gene/23601) would protect memory or independence.

## Check the work

[Initial analysis plan](EXTERNAL_PLAN.md) · [Follow-up checks](CHECKS.md) · [Reproduction](REPLAY.md) · [Source identity](results/marker.json) · [Donor comparisons](results/marker.csv) · [Detection checks](results/depth.csv) · [Stage counts](results/seaad_stages.csv) · [Decomposition](results/marker_checks.json) · [Comparison genes](results/reference_panel.csv)

These numbers are our calculations on the [PsychAD data release](https://psych-ad.org/data/) and the recorded SEA-AD study archives. No patient records or model weights are included here.
