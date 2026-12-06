# Does escitalopram improve agitation enough to offset falls?

A later trial failed to establish that escitalopram improves agitation after initial psychosocial support in Alzheimer’s dementia. A follow-up analysis in the same participants identified a higher risk of falls. This weakens the case for switching from the earlier citalopram result to escitalopram on the assumption of comparable benefit with fewer harms.

In CitAD, 186 people received psychosocial support and were randomized to citalopram or placebo. The trial targeted 30 mg daily. At nine weeks, 34/86 assessed on citalopram and 21/81 assessed on placebo had moderate or marked improvement. Across all 94 and 92 randomized participants, the difference in recorded response was 13.3 per 100. The original ordinal efficacy analysis favored citalopram. Cognitive scores worsened by an additional 1.05 MMSE points and the QT interval increased by an additional 18.1 ms. The 30 mg target exceeds the US labeled maximum of 20 mg daily for people over 60. [CitAD primary trial](https://doi.org/10.1001/jama.2014.93) · [CGIC assessment counts](https://clinicaltrials.gov/study/NCT00898807?tab=results) · [FDA label](https://www.accessdata.fda.gov/drugsatfda_docs/label/2024/020822s055lbl.pdf)

S-CitAD enrolled people whose agitation persisted after three weeks of psychosocial intervention. They continued that intervention and received escitalopram up to 15 mg daily or placebo. At 12 weeks, 29/84 versus 24/89 had a recorded response. Our active-minus-placebo estimate was +7.6 per 100 (95% CI −6.1 to +20.9). The trial enrolled 173 of the planned 392 randomized participants, leaving a clinically relevant effect uncertain. At nine weeks, the proportions with recorded assessments were 26.7% versus 26.3%. Daily function and caregiver burden showed little separation at week 12. QT prolongation was more frequently recorded with escitalopram. [S-CitAD trial and extended tables](https://pmc.ncbi.nlm.nih.gov/articles/PMC12951298/)

Six active and twelve control participants lacked a 12-week response assessment. Counting only assessed participants gave +6.0 responses per 100. Counting every missing participant as improved gave +1.2. All possible completions span −5.9 to +14.7 before sampling uncertainty. [Missing-outcome sensitivity](missing.csv)

In the randomized cohort, 28/84 escitalopram recipients versus 13/89 controls experienced at least one reported fall, an excess of 18.7 per 100 (unadjusted 95% CI 6.0 to 30.9). There were 36 versus 19 falls in total. The participant counts are recovered uniquely from the reported 33.3% and 14.6% and the randomized denominators. The adjusted odds ratio for experiencing a fall was 2.92. [Same-trial falls analysis](https://doi.org/10.1111/jgs.70844)

If one additional person falling is assigned a cost of 0.40 agitation responses, the point-estimated net benefit is approximately zero (7.56 divided by 18.73). At half the value of a response the net is −1.8 response equivalents per 100. These are illustrative preferences, and the joint uncertainty interval crosses zero. The numbers experiencing **both** improvement and freedom from falls could range from 1 to 29 on escitalopram and 11 to 24 on placebo. Linking the two outcomes by participant would narrow this question. [Marginal effects](clinical_effects.csv) · [Preference calculations](preferences.csv) · [Overlap bounds](overlap.csv)
For each scenario, net benefit is the weighted sum of marginal differences. Joint 95% uncertainty bounds use simultaneous Bonferroni-adjusted exact binomial limits for every arm and endpoint. They are conservative and allow arbitrary within-person dependence. The overlap ranges show all counts compatible with the observed margins before allowing for sampling uncertainty.


## Can the earlier trial predict the absolute benefit?

We supplied the comparison trial’s observed placebo frequency and withheld its treated outcome from the calculation. The results below use **additional responders per 100 randomized**. Each model prediction is the median of the previously frozen distribution after translation to the new baseline. The uncertainty scale assumes the new trial has the index trial’s precision. The observed benefit was **7.56**.

| Forecast | Predicted benefit | Absolute error |
| --- | ---: | ---: |
| No effect | 0.00 | 7.56 |
| Same absolute benefit | 13.34 | 5.79 |
| Same relative effect | 15.76 | 8.21 |
| Half the log relative effect | 6.98 | 0.58 |
| ParticleGAN primary | 8.14 | 0.58 |
| ParticleGAN challenger | 9.56 | 2.01 |

The primary ParticleGAN missed the observed benefit by 0.583 responses per 100 and half the log relative effect missed it by 0.578. These forecasts were effectively tied at the precision of this trial. The primary ParticleGAN did not improve on all four simple comparators. One intervention pair cannot establish a general ranking. The patient-outcome weights use the same Alzheimer’s Unified v17 formulation and ParticleGAN 0.16.2. No model was refit or tuned on these outcomes. The public trial data were available during the retrospective design. [Case-level scores](scores.csv) · [Frozen forecasts and sensitivity to placebo frequency and precision](forecasts.csv) · [Decisions at three illustrative benefit thresholds](thresholds.csv) · [Protocol](PROTOCOL.md)

## Reproduction

From the repository root, the integrated replay recreates the original ParticleGAN distributions and then runs this study. The study can also be rerun from the recorded distributions.

```sh
python research/absolute_benefit/forecast.py
python research/absolute_benefit/score.py
python research/absolute_benefit/utility.py
python research/absolute_benefit/missing.py
```
