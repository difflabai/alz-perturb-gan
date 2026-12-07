# Does shingles vaccination prevent dementia?

**Recombinant shingles vaccination prevents shingles. Its effect on dementia remains unresolved.** In ZOE-70, 23 of 6,541 vaccine recipients and 223 of 6,622 placebo recipients in the two-dose efficacy analysis developed confirmed shingles during mean follow-up of 3.7 years. The observed difference was about 30 fewer cases per 1,000. Grade 3 injection-site reactions occurred in 8.5% versus 0.2% in the reactogenicity assessment. Serious adverse events occurred in 16.6% versus 17.5% in the full vaccinated groups. US recommendations cover prevention of shingles and its complications. [ZOE-70](https://pubmed.ncbi.nlm.nih.gov/27626517/) · [Trial results](https://clinicaltrials.gov/study/NCT01165229?tab=results) · [CDC recommendations](https://www.cdc.gov/shingles/hcp/vaccine-considerations/index.html)

![Eligibility effects on diagnosed dementia and three forecasts for English monthly birth cohorts](eligibility.png)

## What changed at the eligibility cutoff?

People born days apart faced different eligibility for the live shingles vaccine. In Wales, eligibility was associated with 1.3 fewer new dementia diagnoses per 100 people over seven years (95% CI 0.2–2.7 fewer). In Australia the difference was 1.8 fewer over 7.4 years (0.4–3.3). Two Ontario cutoffs gave 2.0 fewer over 5.5 years (0.4–3.5 and 0.2–3.8). The Ontario analyses used overlapping populations. Such comparisons can isolate the effect of the offer when other determinants of diagnosis vary smoothly across the birth cutoff. They do not directly measure memory, independence or reversal of established Alzheimer's disease. [Wales](https://www.nature.com/articles/s41586-025-08800-x) · [Australia](https://pubmed.ncbi.nlm.nih.gov/40267506/) · [Ontario](https://pubmed.ncbi.nlm.nih.gov/41579903/)

An independent English preprint studied the same 2013 eligibility policy in a hospital-record population of 6.34 million. Eligibility corresponded to 0.06 fewer hospital-coded dementia diagnoses per 100 over eight years (95% CI 0.40 fewer to 0.27 more). Hospital-coded shingles fell by 0.12 per 100 (0.079–0.153 fewer). An independently held extract of the English records gave a dementia difference of −0.15 points (−0.59 to +0.29). These extracts overlap. The authors reproduced a Welsh association when they applied hospital-only coding in Wales. Endpoint differences explain part of the difference in absolute risks. The evidence leaves geographic differences, uptake and residual bias open. [English preprint and sensitivity analyses](https://www.medrxiv.org/content/10.64898/2026.07.20.26358345v1.full)

## What the model predicted in England

We recovered the plotted Welsh cohort means, removed the age slope separately on either side of the cutoff and trained both ALZ Unified v17 variants with two seeds on the 24 cohort means inside the study bandwidth. Each fit used the current verified ParticleGAN 0.16.2 wheel, 3,000 updates and 4,096 draws per category. The simple Welsh regression recovered a −1.31-point difference. ParticleGAN estimated only −0.050 points. Its small prediction therefore underrepresented the training study's eligibility effect. [Frozen protocol](PROTOCOL.md) · [Source forecasts and learning curves](forecasts.json)

All four model states and forecasts were archived before numerical extraction of the English point series. The published headline differences were already known. We read 193 monthly risks from the native English figure. We then fitted a common background age trend using only the 24 preceding, ineligible months and predicted the first 12 eligible months. Each month received equal scoring weight.

| Shift applied to the local age trend | Mean absolute error in English cohort risk |
| --- | ---: |
| No added shift | 0.165 percentage points |
| ParticleGAN | 0.165 percentage points |
| Welsh local-linear estimate | 1.324 percentage points |

The model missed the 10% improvement criterion. Using 12 preceding months gave 0.260 points of error for the model versus 0.226 for the local trend. Using 36 gave 0.161 versus 0.162. The alternative reading from the visible blue dots, the fitted trends with calendar-month adjustments, and exclusion of the cutoff month are retained. Independently fitting the visible blue disks while masking the red trend gave 0.150 points of error for both the local trend and ParticleGAN, and 1.295 for the Welsh regression. The interval-midpoint and disk-center readings differed by up to 0.29 points for a single month. Across six September placebo cutoffs before eligibility, mean signed error for the local age trend alone ranged from −0.06 to +0.28 points. These are errors on digitized cohort averages. They cannot identify an individual's vaccine benefit. [English cohort data](england.csv) · [Forecast scores](scores.json) · [Sensitivity checks](sensitivity.json)

The model’s near-zero estimate traveled poorly to the headline policy contrasts in Australia and Ontario. It missed those published estimates by 1.75 and 1.95 points, respectively. The ordinary Welsh estimate missed by 0.49 and 0.69. Scaling the Welsh shift in proportion to the Australian recorded uptake jump predicted a reduction of only 0.45 points, against 1.8 reported. These are descriptive comparisons across different populations, recording systems and follow-up times. The published contrasts were known before model fitting. [Cross-country calculations](sensitivity.json)

## From an offer to a dose

Australia's 1.8-point eligibility difference divided by its recorded 16.4-point uptake increase implies about 11 fewer diagnoses per 100 people whose vaccination depended on eligibility. A 20% relative reduction would require an untreated dementia risk near 55% in that group at those point estimates. The analogous Ontario values are 36% and 72%. The second Ontario uptake interval crosses zero, making its ratio particularly unstable. Incomplete vaccination capture would alter these calculations. The people who accept vaccination only when eligible may have a different risk from everyone near the cutoff. A ratio exceeding 100% after substitution of the population's baseline risk does not, by itself, identify their risk. A direct measurement needs linked vaccination and dementia outcomes by eligibility, or randomized follow-up. [Primary Ontario study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13101831/) · [Independent analysis of the implied effects](https://pubmed.ncbi.nlm.nih.gov/42754179/) · [Calculations](evidence.json)

The Welsh authors estimated a 3.5-point benefit of receiving the vaccine using their instrumental-variable analysis (0.6–7.1). Dividing the rounded 1.3-point eligibility estimate by the adjacent-week uptake increase of 47.2 points gives 2.75. The two calculations use different inputs. As a separate sensitivity, assume English patients induced to vaccinate had the estimated 15.24% local background risk and would experience a 20% relative reduction. An uptake jump of about 13 points would then produce the 0.40-point benefit at the upper end of England's benefit interval. The study does not measure the vaccination jump in that English subgroup. [Welsh study](https://www.nature.com/articles/s41586-025-08800-x) · [Sensitivity calculation](sensitivity.json)

## What would change the decision?

Denmark's randomized DAN-ZOSTER trial enrolled 168,460 adults aged 65 or older for its comparison of recombinant vaccine with control, with new dementia assessed over about three years. The Finnish placebo-controlled trial, in adults aged 76 or older, plans 35,000 participants and measures time to a new dementia diagnosis, with a separate Alzheimer's outcome. Neither registry had posted results on December 7, 2026. We froze zero and the Welsh three-year receipt estimate of −2.0 points as benchmarks if Danish cumulative risk differences become available. The comparison crosses vaccine formulations and populations. For Finland we retained the null hazard ratio and event-count scenarios on its registered scale. With 3:1 allocation, proportional hazards and 90% power at two-sided 5%, detecting a hazard ratio of 0.80 takes approximately 1,126 incident diagnoses. The corresponding count for 0.90 is 5,049. [DAN-ZOSTER](https://clinicaltrials.gov/study/NCT07485283) · [Finland](https://clinicaltrials.gov/study/NCT07502560) · [Prespecified comparisons](prospective.json)

## Reproduce

Run from this directory with the shared ALZ training environment, SciPy, Pillow, Matplotlib and Poppler. The source scripts read the native Welsh image and the English manuscript. The clinical check reads the public trial records and the linked publications. Registry changes after the recorded date should be reviewed against the archived snapshot.

```bash
python -B wales.py
for variant in primary challenger; do
  for seed in 22 251; do python -B model.py train "$variant" "$seed"; done
done
python -B model.py freeze
python -B england.py
python -B score.py
python -B evidence.py
python -B verify.py
python -B figure.py
```
