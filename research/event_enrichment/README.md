# How well can a phase 2 trial predict lecanemab-related brain edema?

In Clarity AD, lecanemab produced 10.9 more cases of MRI-detected brain edema or effusion per 100 people treated over 18 months. The excess was greater in people with two APOE ε4 copies. Average cognitive and functional decline were slower with treatment.

Study 201 and Clarity AD compared intravenous lecanemab 10 mg/kg every two weeks with placebo in early symptomatic, amyloid-positive Alzheimer’s disease. A phase 2 protocol amendment limited APOE ε4 carriers in the high-dose arm. They made up 49/161 (30%) treated participants in Study 201 and 620/898 (69%) in Clarity. This shift changes what the pooled safety estimate means for a later population. [Study 201 ARIA tables](https://pmc.ncbi.nlm.nih.gov/articles/PMC10026083/) · [Corrected Clarity safety table](https://pmc.ncbi.nlm.nih.gov/articles/PMC11234521/)

In Clarity, CDR-SB worsened by 1.21 points with lecanemab and 1.66 with placebo over 18 months, an adjusted difference of −0.45 (95% CI −0.67 to −0.23). The ADCS-MCI-ADL daily-function difference favored lecanemab by 2.0 points (95% CI 1.2 to 2.8). These are average changes. The randomized safety population had 25/898 with symptomatic ARIA-E on lecanemab and 0/897 on placebo. Thirteen of the 141 treated people with two ε4 copies had symptomatic ARIA-E. Seven treated participants had a serious adverse event with ARIA-E. Aggregate tables cannot identify the people who gained function and experienced a harm. [Clarity randomized trial](https://doi.org/10.1056/NEJMoa2212948) · [Corrected Clarity safety table](https://pmc.ncbi.nlm.nih.gov/articles/PMC11234521/)

## Randomized outcomes

The event was MRI-detected edema or effusion (ARIA-E). The table counts participants and reports pointwise Newcombe 95% intervals for absolute differences.

| Trial | Active | Placebo | Active minus placebo, percentage points (95% CI) |
| --- | ---: | ---: | ---: |
| Study 201 | 16/161 | 2/245 | +9.1 (+4.8 to +14.7) |
| Clarity AD | 113/898 | 15/897 | +10.9 (+8.6 to +13.3) |

Reweighting the phase 2 genotype-specific event rates to the phase 3 treatment-arm composition predicted 13.1% ARIA-E on lecanemab versus the 12.6% observed. The unadjusted phase 2 estimate was 9.9%. The standardized estimate had an approximate 95% interval of 8.3% to 20.9%, conditional on the target mix. Only 10 people with two ε4 copies received high-dose lecanemab in phase 2. The standardized placebo prediction was 0.77%, compared with 1.67% observed. In Clarity, excess risk versus placebo was 5.0, 9.0 and 28.9 per 100 people with zero, one and two copies. These measured risks can inform counseling about imaging findings and symptoms. [Standardized forecasts](standardized.csv) · [Arm and genotype contrasts with intervals](genotype_contrasts.csv)

## Does enrichment improve the external forecast?

We trained on the first trial, froze each estimate, and scored it against the second. The ordinary and enriched fits share the ALZ Unified v17 architecture, optimizer settings, 3,000 updates and two seeds on ParticleGAN 0.16.2. The enriched fit gives every observed event eight times its usual training weight. We divide the generated odds by eight to correct for that change. The saved learning curves measure error against each fit’s own training distribution. Corrected clinical risks are evaluated separately. The models see aggregate arm counts, with no individual predictors. The source and target populations can differ in ways the counts cannot capture. [Protocol](PROTOCOL.md) · [Shared formulation](../patient_outcomes/formulation.json)

| Source-only forecast | Predicted active event rate | Predicted placebo event rate | Absolute effect error (percentage points) | Mean log loss |
| --- | ---: | ---: | ---: | ---: |
| Observed arm rates | 9.94% | 0.82% | 1.79 | 0.23525 |
| Smoothed arm rates | 10.19% | 1.02% | 1.74 | 0.23406 |
| Common source risk | 4.43% | 4.43% | 10.91 | 0.26422 |
| Separate models, ordinary | 8.81% | 0.01% | 2.11 | 0.27433 |
| Separate models, enriched | 9.85% | 0.30% | 1.37 | 0.24110 |
| Joint model, ordinary | 0.01% | 0.01% | 10.91 | 0.69176 |
| Joint model, enriched | 8.56% | 1.34% | 3.70 | 0.23646 |

The primary enriched model missed the prespecified requirement for an advantage. Compared with observed arm rates, its absolute treatment-effect error changed by −0.4 percentage points and its mean log loss changed by +0.00585 (conditional 95% CI +0.00169 to +0.01001). Against the ordinary separate models its error changed by −0.7 points and its loss by -0.03324 (95% CI -0.04972 to -0.01675). Lower values favor enrichment. One target trial informs this comparison. [All fits and benchmarks](scores.csv) · [Paired loss intervals](comparisons.csv)

Source-arm reconstruction was as follows (active 9.94% observed, 8.81% estimated under ordinary sampling and 9.85% after correcting the enriched estimates / control 0.82% observed, 0.01% estimated under ordinary sampling and 0.30% after correcting the enriched estimates). The [source fit table](source_fit.csv) records positive draws before correction and the actual participant denominator in each arm.

When given the external placebo count, the enriched source odds ratio predicted a treated event rate of 38.57%. The empirical odds ratio predicted 16.25%, and assuming no treatment effect gave 1.73%. The observed treated risk was 12.58%. These forecasts use extra comparator information unavailable to the source-only methods. [Comparator-anchored scores and risk difference and ratio benchmarks](anchored_scores.csv)

## Reproduce

Use the [shared study environment](../clinical_response_replication/README.md) from the repository root. The prepare step reconstructs weighted training rows from the original counts. Freeze needs only the source trial and its saved models. Anchor needs the target comparator. Score requires the target active arm.

```sh
python research/verify_formulation.py --check-pypi
python research/event_enrichment/train.py prepare
python research/event_enrichment/evaluate.py freeze
python research/event_enrichment/evaluate.py anchor
python research/event_enrichment/evaluate.py score
python research/event_enrichment/genotype.py freeze
python research/event_enrichment/genotype.py score
```

To retrain the active-arm enriched primary seed-22 fit, run `python research/event_enrichment/train.py fit enriched active primary 22` after preparing the inputs.
