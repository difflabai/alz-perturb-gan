# Can a blood lithium test select people for an Alzheimer’s prevention trial?

Keep trial enrollment open across the range of baseline serum lithium. Lower lithium in Alzheimer’s prefrontal cortex replicated in a second set of brain banks. The public measurements leave open whether a low blood level identifies a person with low cortical lithium or someone more likely to preserve memory on treatment. Two randomized carbonate trials give mixed cognitive and functional results. [Tissue study](https://doi.org/10.1038/s41586-025-09335-x) · [Brazilian trial](https://doi.org/10.1192/bjp.2019.76) · [LATTICE](https://doi.org/10.1001/jamaneurol.2026.0072)

![Individual cortical and serum lithium measurements by diagnosis in the published human samples](assays.png)

Each dot is one assay. Horizontal solid lines show medians. Dashed lines show the ROSMAP lower quartile among people with no cognitive impairment (NCI), calculated separately for cortex and serum. MCI denotes mild cognitive impairment and AD denotes Alzheimer’s disease. Vertical axes use a logarithmic scale. The public columns have no shared participant key. [Source workbook](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-025-09335-x/MediaObjects/41586_2025_9335_MOESM21_ESM.xlsx)

## What replicated in human tissue

In ROSMAP the average cortical concentration was 2.36 ng/g wet tissue in 177 NCI cases, 1.90 in 66 MCI cases and 1.80 in 105 AD cases. In independent brain banks the means were 3.51 in 22 NCI cases and 1.68 in 21 AD cases. The ROSMAP NCI lower quartile of 1.4035 ng/g flagged 8/21 independent AD cases and 5/22 NCI cases. The independent cohort has no MCI group. An individual concentration can occur in either diagnosis. [Original publication, Figure 1](https://doi.org/10.1038/s41586-025-09335-x) · [External scores](scores.json)

Four conditional ParticleGAN fits used the shared ALZ Unified v17 formulation, the verified PyPI 0.16.2 wheel and 3,000 updates each. The training cases, model weights and draws were frozen before extracting the independent column in full. We already knew the authors’ direction and sample sizes. The model forecast diagnosis from tissue with equal prior probabilities and forecast the concentration distribution within each diagnosis. Both loss measures give equal weight to the two external groups. Lower scores are better. [Protocol](PROTOCOL.md) · [Frozen fits](https://github.com/difflabai/alz-perturb-gan/tree/5b8e8017c6640a480ab1a134e84a0b4fb8a66da2/research/lithium_selection) · [Individual predictions](predictions.csv)

| Development forecast | Diagnosis probability, Brier loss | Concentration, CRPS on log ng/g |
| --- | ---: | ---: |
| Pool all diagnoses | 0.2500 | 0.4556 |
| Observed concentrations within diagnosis | 0.2028 | 0.4275 |
| Log-normal within diagnosis | 0.2050 | 0.4310 |
| Primary ParticleGAN | 0.1975 | 0.4313 |
| Challenger ParticleGAN | 0.1958 | 0.4309 |

Both models improved the diagnosis score and lost to observed concentrations on the distribution score. Neither passed the joint advancement rule. The primary model’s Brier difference from the observed-data method was −0.0052 (exploratory 95% paired bootstrap interval −0.0118 to +0.0016). Resampling the 43 external cases within diagnosis keeps the fitted forecasts fixed. Tissue classification at autopsy has no demonstrated use for predicting a living participant’s response to lithium. [Scoring code and definitions](score.py) · [Scores and bootstrap intervals](scores.json)

## What a blood cutoff could miss

Mean serum lithium was 4.39 ng/mL in NCI, 4.33 in MCI and 4.05 in AD. The NCI lower quartile was 2.965 ng/mL. The tissue, serum and ratio panels report different numbers of cases. We tested all within-diagnosis cortex–serum combinations against each published percentage ratio, following the prespecified precision and multiplicity rules. At relative tolerance 1 in 10 million there was one numerically compatible NCI pair, zero MCI pairs and zero AD pairs. Loosening the tolerance to 1 in 100,000 yielded two compatible MCI pairs. Numerical agreement alone cannot verify identity. The prespecified 80% linkage requirement for fitting a blood-based predictor failed. [Blood forecast protocol](SERUM_PROTOCOL.md) · [Linkage results and precision checks](selection.json)

| Diagnosis | Low cortex among measured | Low serum among measured | Cases with a reported ratio | Possible low cortex among paired cases | Possible low cortex missed by serum |
| --- | ---: | ---: | ---: | ---: | ---: |
| NCI | 45/177 | 36/141 | 133 | 1–45 | 0–45 |
| MCI | 22/66 | 15/62 | 58 | 14–22 | 0–22 |
| AD | 46/105 | 28/101 | 94 | 35–46 | 7–46 |

These are arithmetic bounds assuming each ratio case contributed a measurement to both published panels. They use the counts on each side and allow every cross-tabulation consistent with them. In MCI, 24%–38% of the 58 paired cases could have low cortical lithium. Among those selected by serum, the corresponding fraction could be anywhere from 0% to 100%. In AD, even the most favorable pairing misses seven low-cortex cases and sensitivity is at most 80%. The ranges describe missing linkage. Marginal Wilson intervals in the results file describe sampling uncertainty separately, conditional on the reference cutoffs. The thresholds have no established clinical deficiency interpretation. [Bounds calculation](linkage.py) · [Full results](selection.json)

## What the clinical trials measured

- **Brazilian carbonate trial.** Sixty-one people with amnestic MCI were randomized, 31 to lithium and 30 to placebo. Fifty-two completed the two-year double-blind period. The authors reported small favorable differences on global cognition and the Clinical Dementia Rating Sum of Boxes. Mean lithium-arm serum concentration was 0.39 mEq/L during this period. Over up to four years, including a single-blind extension with attrition, 5 and 9 participants respectively progressed to dementia (reported P = 0.06). The earlier 12-month paper used the same cohort. [Two-year trial and extension](https://doi.org/10.1192/bjp.2019.76)
- **US LATTICE carbonate trial.** Eighty participants with MCI started treatment. None of six coprimary outcomes met the prespecified P < 0.01 threshold. Annual decline in delayed verbal recall was 0.73 points with lithium and 1.42 with placebo, a difference of +0.69 points/year (95% CI +0.01 to +1.37). The cognitive composite incorporating everyday tasks differed by +0.087 points/year (−0.59 to +0.77). Only 21 participants were amyloid-positive. Serious adverse events affected 12/41 on lithium and 9/39 on placebo, with none judged definitely treatment-related. Lithium-arm completers averaged 0.17 mEq/L, approximately 1,180 ng/mL of elemental lithium. This achieved treatment concentration and the endogenous serum quartile answer different questions. [Publication, Tables 1–2](https://pmc.ncbi.nlm.nih.gov/articles/PMC12954601/) · [Registered outcomes and harms](https://clinicaltrials.gov/study/NCT03185208?tab=results)
- **Other blood markers.** In 110 people with MCI, a cross-sectional analysis found an interaction between trace plasma lithium and APOE ε4 on a global cognitive score (P = 0.022). There were 17 ε4 carriers and the association weakened with additional adjustment. In a secondary LATTICE preprint, baseline GDF15 showed a treatment interaction on functional decline in the amnestic subgroup. Both require independent follow-up. Neither tested whether low endogenous lithium predicted benefit from randomized treatment. [Usuki cohort](https://doi.org/10.1002/trc2.70349) · [LATTICE proteomic preprint](https://pubmed.ncbi.nlm.nih.gov/43100288/)
- **Orotate.** As of December 7, 2026, three ClinicalTrials.gov records naming lithium orotate were listed as awaiting recruitment with no posted results. Two randomized studies focus on feasibility and safety. One plans 40 participants, the other 125 randomized adults plus up to 125 study partners. The third is an observational study planning 200 participants with MMSE follow-up. These designs have yet to establish preserved memory or daily function on orotate. [LiO-AD](https://clinicaltrials.gov/study/NCT07459959) · [Dose-ranging study](https://clinicaltrials.gov/study/NCT07940335) · [Observational study](https://clinicaltrials.gov/study/NCT07947953)

The immediate research decision is to collect a pretreatment trace assay in both randomized arms while retaining people above and below the reference cutoff. Prespecify the treatment-by-baseline-lithium interaction on delayed memory and everyday function. Measure achieved exposure, kidney and thyroid function, adverse events and discontinuation by arm. A reproducible difference in benefit and tolerability between marker levels would justify testing an enrollment rule. A linked pre-treatment serum and reference brain measurement would answer the separate question of tissue prediction.

## Reproduce

From the repository root, use the shared ALZ training environment plus SciPy, scikit-learn, openpyxl and Matplotlib. The source script fetches the workbook if absent and verifies its digest. The default analysis commands check the archived outputs. Each fit command retrains and compares all saved tensors and readouts. [ALZ model settings](../replication_priorities/inputs/formulation.json)

```bash
python -B research/lithium_selection/sources.py /tmp/aron-source-data.xlsx
python -B research/replication_priorities/risk_readout/train.py --check-pypi
for variant in primary challenger; do
  for seed in 22 251; do
    python -B research/lithium_selection/fit.py "$variant" "$seed"
  done
done
python -B research/lithium_selection/linkage.py
python -B research/lithium_selection/score.py
python -B research/lithium_selection/plot.py
```
