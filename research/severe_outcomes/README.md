# How often does lecanemab-associated brain edema cause symptoms?

In Clarity AD, 25 of 898 people taking lecanemab and 0 of 897 on placebo experienced symptomatic brain edema or effusion over 18 months. Among treated people with two APOE ε4 copies, 13 of 141 (9.2%) had symptoms.

Study 201 and Clarity AD tested intravenous lecanemab 10 mg/kg every two weeks in early symptomatic, amyloid-positive Alzheimer’s disease. On average in Clarity, cognitive and functional decline were slower with treatment. The 18-month CDR-SB difference was −0.45 points (95% CI −0.67 to −0.23) and the daily-function difference on ADCS-MCI-ADL was +2.0 points (1.2 to 2.8). Seven treated participants had a serious adverse event with ARIA-E, versus zero on placebo. Trial averages do not resolve how much benefit and harm any individual experienced. [Clarity trial](https://doi.org/10.1056/NEJMoa2212948) · [Corrected safety analysis, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC11234521/)

The FDA clinical review counts five symptomatic ARIA-E cases at this dose in Study 201. The initial paper described three. The review describes additional symptomatic cases identified when the sponsor checked narratives against the case forms. Of the five in the proposed-dose group, four carried two ε4 copies and one was a noncarrier. Two homozygotes had severe symptoms. The phase 2 amendment restricted carrier enrollment in the high-dose group. [FDA clinical review, Table 56](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2023/761269Orig1s000MedR.pdf#page=119) · [FDA summary](https://www.accessdata.fda.gov/drugsatfda_docs/summary_review/2023/761269Orig1s000SumR.pdf#page=6) · [Original Study 201 report](https://pmc.ncbi.nlm.nih.gov/articles/PMC8053280/) · [Subsequent genotype analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC10026083/)

## What the trials measured

Each row counts people with at least one event. Differences are active minus comparator per 100 participants, with pointwise Newcombe 95% confidence intervals. The within-affected fraction describes each observed group. Randomization does not preserve comparability after selecting people who experienced an event.

| Trial | Outcome | Active | Comparator | Difference per 100 (95% CI) |
|---|---|---:|---:|---:|
| Study 201 | MRI-detected ARIA-E | 16/161 | 2/245 | +9.12 (+4.84 to +14.75) |
| Study 201 | Symptomatic ARIA-E | 5/161 | 0/245 | +3.11 (+0.76 to +7.06) |
| Study 201 | Symptomatic ARIA-E among those with mri-detected aria-e | 5/16 | 0/2 | +31.25 (−36.70 to +55.60) |
| Clarity AD | MRI-detected ARIA-E | 113/898 | 15/897 | +10.91 (+8.63 to +13.33) |
| Clarity AD | Symptomatic ARIA-E | 25/898 | 0/897 | +2.78 (+1.80 to +4.08) |
| Clarity AD | Symptomatic ARIA-E among those with mri-detected aria-e | 25/113 | 0/15 | +22.12 (+0.67 to +30.62) |

## APOE and symptomatic risk

In Clarity, symptomatic ARIA-E occurred in 13/141 treated ε4 homozygotes, 8/479 heterozygotes and 4/278 noncarriers, with zero cases on placebo in each group. The phase 2 conditional fractions rested on just 4/7 affected carriers and 1/9 affected noncarriers. Applying their smoothed fractions to Clarity’s affected genotype counts predicted symptoms in 6.39% of treated participants. Using only the smoothed treatment-arm fraction predicted 4.07%. Clarity observed 2.78%. Among treated carriers with MRI findings the fraction symptomatic fell from 4/7 to 21/98. These external genotype-specific measurements give a better basis for discussing risk than transferring symptoms from seven affected carriers. [Genotype calculations, including Wilson intervals](carrier_scores.csv) · [Clarity safety table](https://pmc.ncbi.nlm.nih.gov/articles/PMC11234521/)

## External prediction

The direct model learns symptomatic aria-e among all source participants. The conditional model learns its frequency among those with mri-detected aria-e. In the external update every conditional method receives the broader event count and population size in both target arms. It multiplies each broader-event rate by its source estimate of the fraction with the specific outcome. The target’s specific events are withheld until scoring. The trial results were public at selection. This is a retrospective test. [Frozen rules](PROTOCOL.md) · [Source counts](source.csv) · [Model draws by arm and seed](draws.csv)

| Method | Source-only difference per 100 | Updated difference per 100 | Updated absolute error per 100 | Updated log loss among affected |
|---|---:|---:|---:|---:|
| Conditional ParticleGAN, primary | +3.22 | +4.07 | 1.29 | 0.2771 |
| Conditional ParticleGAN, alternative | +3.22 | +4.07 | 1.29 | 0.2771 |
| Direct ParticleGAN, primary | +1.54 | — | — | — |
| Direct ParticleGAN, alternative | +1.54 | — | — | — |
| Smoothed arm fractions | +3.08 | +3.79 | 1.01 | 0.3682 |
| Observed arm fractions | +3.11 | +3.93 | 1.15 | 0.2746 |
| Pooled fraction | +2.64 | +3.16 | 0.37 | 0.4411 |
| Learned shrinkage | +3.08 | +3.79 | 1.01 | 0.3682 |

The primary model missed the prespecified criteria for preferring it over both benchmarks. With the broader event count available, its absolute error in the treatment difference was 1.29 per 100, compared with 1.01 for smoothed arm fractions and 1.01 for learned shrinkage. Its own source-only conditional error was 0.43 per 100. Leave-one-person-out prediction in the source selected a pooled weight of 0. [Arm-level predictions and both losses](scores.csv) · [Source cross-validation](pooling.csv)

The primary conditional fit generated zero placebo positives across 8,192 draws, from a source group of just two people with MRI-detected edema. Clarity observed zero symptoms among 15 placebo participants with edema. That match drives the model’s lower conditional loss. The paired interval is conditional on the observed outcomes and fixed forecasts. With zero observed events in one arm, it cannot capture the uncertainty about its underlying risk.

Between the two trials, the crude treatment difference for the specific outcome changed by −0.32 per 100. A symmetric arithmetic decomposition assigns +0.71 to changes in broader-event frequency and −1.03 to changes in the fraction with the specific outcome. The components describe the observed counts and can offset each other. [Arm-specific decomposition](decomposition.csv) · [Paired loss comparisons and 95% intervals](comparisons.csv)

## Reproduce

Use the [shared study environment](../clinical_response_replication/README.md). All 16 fits use ParticleGAN 0.16.2 and the [ALZ Unified v17 formulation](../patient_outcomes/formulation.json), with two seeds per arm, method and transport setting, 3,000 updates per fit and 4,096 draws. Each training row stores observed participant counts. Generated draws add no participants.

```sh
python research/verify_formulation.py --check-pypi
python research/severe_outcomes/train.py prepare
python research/severe_outcomes/analyze.py freeze
python research/severe_outcomes/analyze.py update
python research/severe_outcomes/analyze.py score
python research/severe_outcomes/carrier.py update
python research/severe_outcomes/carrier.py score
```

Refit one model with `python research/severe_outcomes/train.py fit conditional active primary 22`. The [archived fits](fits) include receipts and learning curves.
