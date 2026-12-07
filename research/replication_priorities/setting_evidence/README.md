# Does early evidence for donepezil predict improved daily function in Lewy body dementia?

In a 12-week Japanese randomized trial, global clinical status improved to some degree in **33/74 (44.6%)** evaluable participants on the donepezil strategy and **24/76 (31.6%)** on placebo. The difference was 13.0 percentage points (approximate 95% CI −2.5 to 27.7). The trial’s primary comparison across all seven global rating categories had P=0.408. Patients assigned donepezil were titrated toward 10 mg, with dose reduction allowed for adverse effects. [Phase IV trial, Tables 2, 3 and 6](https://doi.org/10.1111/psyg.13091)

| Week-12 outcome | Donepezil | Placebo | Difference per 100 (95% CI) |
| --- | ---: | ---: | ---: |
| Global improvement | 33/74 | 24/76 | +13.0 (−2.5 to +27.7) |
| Improvement in cognitive ratings | 40/74 | 24/76 | +22.5 (+6.6 to +36.8) |
| Improvement in daily-activity ratings | 16/74 | 17/76 | −0.7 (−13.9 to +12.5) |
| Any adverse event | 56/81 | 34/79 | +26.1 (+10.7 to +39.8) |
| Nausea | 9/81 | 1/79 | +9.8 (+2.3 to +18.6) |

Domain improvement includes the intermediate grade between no change and minimal improvement, following the authors’ cognitive-domain grouping. The published ordinal comparisons yielded P=0.006 for cognition and P=0.425 for daily activities. Safety counts cover all randomized participants. Intervals above are unadjusted Newcombe intervals for binary contrasts. These results support a possible short-term cognitive benefit and leave the effect on everyday function uncertain. [Source counts](observed.csv) · [Calculated effects and intervals](effects.csv)

## Did the model improve the forecast?

In the earlier phase II trial, 18/28 evaluable participants in the 10 mg group and 10/30 on placebo had global improvement, a difference of 31.0 points. We trained four ALZ Unified-v17 fits on those two groups and tested them in the separate phase IV cohort. The primary positive-draw forecast predicted **19.9 points**, about 6.8 points above the observed difference. Treating both groups as having the same risk gave a 13.0-point error. Carrying the source difference forward gave a 17.9-point error. The primary model’s equal-arm Brier score was 0.2458 versus 0.2462 for a common risk. The paired score difference was −0.0004 (approximate 95% CI −0.0161 to +0.0153), conditional on the fixed forecasts. [Phase II randomized trial, Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC3504981/) · [Training protocol](PROTOCOL.md) · [All scores](scores.csv)

An exploratory calculation added after inspecting the primary scores moved each source arm halfway toward the pooled source rate. It predicted a 15.5-point difference and scored 0.2427. This one retrospective comparison does not establish an advantage for the neural model. All binary analyses use the published evaluable denominators and last observation carried forward. [Paired score comparisons](paired_brier.csv)

These participants had clinically diagnosed Lewy body dementia. The pending donanemab trial requires evidence of both amyloid and alpha-synuclein pathology. An independent observational study found mean annual MoCA decline of 3.24 points in people positive for alpha-synuclein seeding and AD biomarkers versus 1.19 in those positive for seeding without AD biomarkers. That finding concerns prognosis. Neither it nor the donepezil trial supplies a treatment effect for donanemab in the mixed-pathology group. [Biomarker cohort](https://pubmed.ncbi.nlm.nih.gov/41248454/) · [Prospective donanemab forecast](../prospective/README.md)

From the repository root, use `python3 research/replication_priorities/setting_evidence/evaluate.py` to verify the scores offline. To reproduce the four model fits, install the [pinned dependencies](../risk_readout/requirements.txt) and run `python3 research/replication_priorities/setting_evidence/fit.py`. Both settings use two seeds and 3,000 updates with ParticleGAN 0.16.2 and the shared ALZ formulation. [Formulation](../inputs/formulation.json) · [Seed-level readouts](draws.csv)
