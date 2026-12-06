# Does the rivastigmine patch preserve global clinical status across two 24-week trials?

In mild-to-moderate Alzheimer’s disease, a 9.5 mg/24 h rivastigmine patch produced a modest average cognitive advantage over placebo in two 24-week randomized studies. The differences were 1.6 ADAS-Cog points in IDEAL and 1.2 ADAS-J cog points in Japan. The Japanese study’s co-primary clinician global comparison gave p = 0.067. Its secondary disability score declined 1.9 points on the patch and 4.2 points on placebo. This supports discussing a possible symptomatic benefit while setting a specific functional goal with the patient and caregiver. [IDEAL trial](https://doi.org/10.1002/gps.1788) · [Japanese trial, Tables 2–4](https://pmc.ncbi.nlm.nih.gov/articles/PMC3199883/)

How much improvement a patient could notice depends on the threshold. In IDEAL, 77/248 patch and 78/278 placebo recipients were rated at least minimally improved, a difference of **+3.0 percentage points** (unadjusted 95% CI −4.8 to +10.8). When maintaining the starting global rating also counted as success, 182/248 versus 169/278 qualified, a difference of **+12.6 points** (+4.5 to +20.4). In Japan, the corresponding differences were +6.5 points for any improvement (59/270 vs 41/267, −0.1 to +13.0) and +5.3 for maintenance or improvement (168/270 vs 152/267, −3.0 to +13.5). When the threshold required at least moderate improvement, differences were +3.6 and +0.3 points, respectively. The patch had a clearer signal for avoiding deterioration in IDEAL than for producing substantial global recovery. [IDEAL, Table 4](https://doi.org/10.1002/gps.1788) · [Japanese trial, Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC3199883/) · [Seven-category counts](ordinal.csv)

Both clinician global instruments include caregiver information and use seven ordered ratings. The two studies used different instruments and carried forward the last observation within their efficacy populations. IDEAL randomized 293 to the standard patch and 302 to placebo. Japan randomized 287 and 288. Treating everyone excluded from the specified rating denominator as potentially improved or unimproved gives sample differences from −7.5 to +15.8 points in IDEAL and −1.0 to +12.2 in Japan. These bounds vary exclusions only. Earlier ratings carried forward leave further uncertainty about actual week-24 status. [FDA disposition table](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2007/022083s000_MedR_P1.pdf#page=69) · [Clinical estimates and intervals](effects.json)

The practical cost includes skin reactions and early withdrawal. In Japan, application-site erythema occurred in 113/287 patch and 55/286 placebo recipients. Adverse events led 11.8% and 7.7% to discontinue. IDEAL also recorded more early adverse-event discontinuations with the standard patch than placebo (11% vs 6%). These data concern symptomatic treatment over six months. Long-term independence and disease modification require different evidence. [IDEAL safety results](https://doi.org/10.1002/gps.1788) · [Japanese safety results](https://pmc.ncbi.nlm.nih.gov/articles/PMC3199883/)

## Can one cohort predict the treated rate in the other?

Each training fit used only one treatment arm of one cohort. Two binary coordinates record inclusion in the endpoint analysis and the reported event. We froze the source odds ratio and applied it to the other cohort’s placebo odds. That conditional forecast requires a local placebo event rate. We then restored the target treated count and repeated the test in reverse. The two directions reuse the same cohorts. [Design and advancement rule](PROTOCOL.md) · [ALZ Unified v17 settings](../patient_outcomes/formulation.json)

The two targets are IDEAL (0) and Japanese trial (1). The observed treated rates were 31.05% and 21.85%. The absolute error is measured in percentage points. Each empirical treatment-effect reference and each model uses the same small-sample correction to its source rates.

| Forecast | Target 0 rate (%) | Target 1 rate (%) | Target 0 error (pp) | Target 1 error (pp) |
| --- | ---: | ---: | ---: | ---: |
| ParticleGAN primary odds ratio | 44.50 | 14.01 | 13.45 | 7.84 |
| ParticleGAN challenger odds ratio | 44.50 | 14.01 | 13.45 | 7.84 |
| Observed source odds ratio | 37.45 | 17.31 | 6.41 | 4.54 |
| Observed source risk ratio | 39.78 | 16.99 | 8.73 | 4.87 |
| Observed source risk difference | 34.53 | 18.34 | 3.48 | 3.51 |
| Source active-arm rate | 21.96 | 31.12 | 9.09 | 9.27 |
| Target placebo rate | 28.06 | 15.36 | 2.99 | 6.50 |

Neither variant beat every simple method on both measures in both directions. The lowest absolute errors came from target placebo rate for target 0 and observed source risk difference for target 1. The binomial log loss also uses the observed target active outcomes. It evaluates the same binary prediction and supplies no independent replication. [Both scores in each direction](scores.csv) · [Advancement decision](decision.json)

Sixteen arm-specific fits used both ParticleGAN 0.16.2 transport settings and seeds 22 and 251. We counted 122 of 65,536 generated pairs with the event coded outside the analysis set. The transfer calculation conditions on generated inclusion. The mean in-training absolute error for the documented joint event rate at 300, 1,000 and 3,000 updates was 2.0, 2.1 and 2.4 percentage points, respectively. In IDEAL, the smoothed observed active-minus-placebo difference was +3.0 percentage points. The primary fitted difference was −2.2. The fit reversed the direction of the source comparison before transfer. The external comparisons above determine the model decision. [Checkpoint receipts and learning curves](fits) · [Source cohort 0 draws](draws0.csv) · [Source cohort 1 draws](draws1.csv)

At each fixed seed, changing the transport settings produced identical saved generator, critic and prior tensors in all eight comparisons in this study. Changing the seed changed tensors in each of the four cohort–arm fits. The two settings therefore give one distinct forecast per seed here. Across the 43 registered fit groups at the time of this audit, 52 of 86 same-seed comparisons were identical. [Checkpoint comparison](variant_audit.csv) · [Audited fit groups](variant_groups.txt)

## Reproduce

Use the Python 3.11 environment from the [arm-specific study](../arm_specific_response/README.md). The verifier checks the current PyPI release, published wheel, installed sources, training records and saved tensors. Run from the repository root.

```sh
python -B research/verify_formulation.py --check-pypi
for cohort in 0 1; do python -B research/clinical_response_replication/replicate.py prepare "$cohort"; done
for cohort in 0 1; do
  python -B research/clinical_response_replication/replicate.py freeze "$cohort"
  python -B research/clinical_response_replication/transfer.py predict "$cohort"
done
python -B research/clinical_response_replication/transfer.py score
python -B research/clinical_response_replication/outcomes.py
python -B research/clinical_response_replication/details.py
python -B research/clinical_response_replication/variant_audit.py
```

To repeat an individual fit, for example, run `python -B research/clinical_response_replication/replicate.py fit 0 comparator primary 22` in a separate checkout. The frozen prediction for target 1 uses cohort 0 weights and the target comparator table. The active target input is needed only for scoring.
