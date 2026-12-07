# Does genotype-specific edema risk transfer from donanemab to lecanemab?

In Clarity AD, the excess risk of MRI-detected edema or effusion (ARIA-E) on lecanemab versus placebo was **5.0, 9.0 and 28.9 percentage points** in people with zero, one and two APOE ε4 copies, respectively. Comparing the two-copy and zero-copy groups directly, the excess was 23.8 points greater (approximate 95% CI 14.6 to 32.6). For symptomatic edema the analogous difference was 7.8 points (2.6 to 13.9). These are exploratory, unadjusted differences between independent genotype strata at 18 months. The estimates use randomized core participants only. [Clarity AD safety results, table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC11084061/) · [Group effects](genotype_effects.csv) · [Differences between effects](genotype_contrasts.csv)

| APOE ε4 copies | Any ARIA-E on lecanemab | Any ARIA-E on placebo | Symptomatic ARIA-E on lecanemab | Donanemab model forecast for any ARIA-E on active drug |
|---|---:|---:|---:|---:|
| Zero | 15/278 (5.4%) | 1/286 (0.3%) | 4/278 (1.4%) | 15.7% |
| One | 52/479 (10.9%) | 9/478 (1.9%) | 8/479 (1.7%) | 22.6% |
| Two | 46/141 (32.6%) | 5/133 (3.8%) | 13/141 (9.2%) | 40.7% |

The placebo group had zero symptomatic events. People with two copies accounted for 13 of 25 symptomatic cases on lecanemab. The trial-wide difference in decline on the Clinical Dementia Rating–Sum of Boxes favored lecanemab by 0.45 points at 18 months. In the exploratory two-copy subgroup, the primary cognitive/functional endpoint showed no observed benefit, while secondary cognitive and daily-function measures favored treatment. Genotype provides drug-specific safety information for counseling. Individual benefit remains uncertain. [Randomized clinical trial](https://doi.org/10.1056/NEJMoa2212948) · [US prescribing information, section 14](https://dailymed.nlm.nih.gov/dailymed/fda/fdaDrugXsl.cfm?setid=9d1ff786-e577-410a-a273-c4d7d0e4e975&type=display)

The source model learned from original-schedule donanemab versus placebo in TRAILBLAZER-ALZ 2. It preserved the risk ordering and overestimated each lecanemab active-arm risk by 8.1 to 11.8 points. Averaging absolute errors across both arms and the three genotypes gave 5.20 points for ParticleGAN, 5.16 for raw genotype-specific source rates and 7.25 for genotype-blind counts. Transferring odds ratios to the measured Clarity AD placebo rates made the model’s active-arm mean error 15.91 points. In noncarriers the source placebo frequency was 2/250 (0.8%) and the model estimated 0.18%, inflating the source odds ratio from 23 to 104. Drug, dosing and trial population also changed. These comparisons cannot establish the relative safety or efficacy of the two drugs in the same patients. [Source trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC10352931/) · [Source fits](../pretreatment/README.md)

## Reproduction

The source models use ParticleGAN 0.16.2, both ALZ Unified v17 settings, two seeds and eightfold event enrichment. The runs retain both positive-draw and continuous readouts. Target counts played no part in fitting them. Direct forecasts and forecasts conditional on the observed target comparator risk have separate scores. Mean errors use equal weight for each stratum and each arm. A sensitivity analysis weights errors by the number of observed people in each arm. Confidence intervals use the observed participants. The duration conversion assumes a constant event hazard and ignores competing risks and censoring. [Analysis design](PROTOCOL.md) · [Observed counts](targets.csv) · [Direct risks](risks.csv) · [Conditional risks](conditional.csv) · [Prediction errors](scores.csv)

Run from the repository root.

```sh
root=research/replication_priorities
python3 -B "$root/marker_replication/evaluate.py"
python3 -B "$root/marker_replication/symptoms.py"
```
