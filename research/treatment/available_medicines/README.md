# Which available medicines are worth following up?

**No new use met all the criteria in this review.** We found several low-cost treatments with useful results in specific groups. For Alzheimer’s disease, the strongest next test is whether people maintain daily function on affordable symptomatic treatment when cost and follow-up are comparable. For prevention, the clearest signal came from managing uncontrolled hypertension. Neither result shows reversal of established damage.

[Research handoff](../seaad_jepa/HANDOFF.md) · [Alzheimer’s](AD.md) · [Prevention](PRESSURE.md) · [COPD](COPD.md) · [Osteoporosis](BONE.md) · [Prices and formulations](ACCESS.md) · [Integrity checks](INTEGRITY.md)

Research review, 24 December 2026. These findings help choose experiments. They cannot guide an individual change in medication. Clinical decisions require a clinician who knows the person’s diagnoses, medicines and risks.

## Which Alzheimer’s medicine should serve as the low-cost reference?

**[The direct trials favor keeping donepezil as the inexpensive reference](extension/direct/README.md).** Neither drug clearly preserved everyday skills better. In the strongest year-long comparison, galantamine averaged **0.21 points less decline on a 60-point scale**. The approximate 95% interval was −1.80 to +2.22. The [sponsor’s withdrawal counts](extension/direct/UK.md) show 149 of 188 people completed the trial. In a different US study, the gap in unconfirmed use fell from 14.22 to 0.59 per 100 if we assumed that everyone who cited cost had stayed on therapy. This scenario leaves the effect of equal access an open question.

## What did the wider search add?

We [checked the remaining 275 registry matches](extension/README.md) and [looked for results outside the registry](extension/VISIBILITY.md). Across both reviews we extracted 75 comparisons from 68 registrations, independently reproduced 331 differences in risk and checked [52 marketed formulations](extension/PRODUCTS.md). We also checked 10 supplement labels. The dates and counts below refer to the first review.

**[Resveratrol](extension/tolerability/RESVERATROL.md) needs a safety and data check first.** Three studies suggested slower loss of daily skills with different products. In the largest, the interval for the unadjusted change included zero. Diarrhea affected 26/64 vs 7/55 people, an excess of 27.90 per 100. Daily function was secondary. We also found reasons for caution about [two prevention leads](extension/PREVENTION.md), [losartan for COPD admissions](extension/FLARES.md) and [vitamin K1 for fracture prevention](extension/FRACTURES.md). On [earlier versions of trial records](extension/history/README.md), some promising memory tests were absent from the original primary outcomes.

The [symptom review](extension/tolerability/README.md) checked 9,707 adverse-event comparisons. Nausea with galantamine and higher-dose donepezil, weight loss with roflumilast and flu-like illness with zoledronic acid matter when comparing treatments people can keep taking. [See all 40 differences that survived adjustment within a treatment pair](extension/tolerability/RESULTS.md).

## Which decisions could change?

| Question | What held up | What to do with the result |
|---|---|---|
| **[Everyday function](AD.md)** | Among people with moderate to severe Alzheimer’s already taking donepezil, [continuation vs withdrawal](https://pubmed.ncbi.nlm.nih.gov/22397651/) gave 3.0 points less impairment on a 60-point scale at 52 weeks. That fell below the trial’s 3.5-point threshold. In a [separate trial](https://clinicaltrials.gov/study/NCT00478205?tab=results), 23 vs 10 mg produced the same mean daily-function change and 10.53 more withdrawals attributed to adverse events per 100. | Keep standard donepezil as an inexpensive reference. A [head-to-head trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC6604617/#T2) recorded nine cost-related adherence problems on galantamine vs zero on donepezil. Repeat with comparable patient costs and measure daily function and harms. Neither trial establishes galantamine superiority. |
| **[Prevention in hypertension](PRESSURE.md)** | A [village-randomized program](https://www.nature.com/articles/s41591-025-03616-8) found dementia in 668/14,541 vs 734/13,594 assessed at four years. The crude gap was 0.81 fewer per 100. The [seven-year update](https://www.escardio.org/news/press/press-releases/long-term-intensive-blood-pressure-control-reduces-dementia-risk/) reported 1.70 fewer per 100 in the same cohort. | Test whether one well-tolerated regimen offers more protection at comparable blood pressure. The program included several drugs and other support. The outcome was all-cause dementia. Baseline status, missing assessments and death limit inference. |
| **[Repeated COPD flares](COPD.md)** | With [azithromycin added to usual care](https://pmc.ncbi.nlm.nih.gov/articles/PMC3220999/), 317/558 vs 380/559 selected patients with follow-up had a treated flare within a year. That is 11.17 fewer per 100. Even extreme assignments for the 25 excluded from this count leave at least 8.71 fewer per 100. | Keep this restricted use as a reference. Admission benefit remains uncertain. Hearing changes, heart rhythm risk and antibiotic resistance matter. Compare options under the same inhaled treatment with systematic safety checks. |
| **[Another clinical fracture](BONE.md)** | In women with a prior vertebral fracture, [daily alendronate](https://pubmed.ncbi.nlm.nih.gov/8950879/) gave 4.61 fewer per 100 over three years. After hip repair, [annual zoledronic acid](https://pubmed.ncbi.nlm.nih.gov/17878149/) gave 4.45 fewer per 100 across variable follow-up, median 1.9 years. Both numbers use crude counts. | Study access and completed treatment in people eligible for both routes. Kidney function, ability to take oral medication safely and infusion logistics change feasibility. The trials used different people and time windows. |

## What about inexpensive or nonprescription products?

* **[Vitamin E in dementia](AD.md).** One trial found a smaller decline on a daily-activity scale. The effect on increasing dependence was unclear. There are bleeding risks and [NICE advises against this use](https://www.nice.org.uk/guidance/ng97/chapter/recommendations). Require independent confirmation and measured harms.
* **[Oral acetylcysteine for COPD](COPD.md).** The inexpensive English formulation exists. Its usual labeled daily amount differs from the exposure in pivotal trials. Exacerbation findings varied with population and outcome definition. A correction notice also remains unresolved.
* **[Calcium plus vitamin D in residential care](BONE.md).** A [three-year follow-up](https://www.bmj.com/content/308/6936/1081) found 2.50 fewer hip fractures per 100 very old women. The same claim cannot be made for vitamin D alone in unselected adults. A [large annual dose](https://jamanetwork.com/journals/jama/fullarticle/186060) increased falls.

The [first availability review](ACCESS.md) verified 34 forms in US pharmacy or English dispensing data, including 25 in both. Any jurisdiction was eligible. This is a two-market check. A low acquisition price does not establish patient access, target exposure or benefit.

## Read the balance within each trial

![Each row shows one treatment compared to its control. Absolute risk differences and 95% intervals come from people with at least one recorded event.](risk.svg)

These comparisons use observed counts. The chart omits scores, rates of repeated events and cluster trials. The disease reviews give the adjusted time analyses and limitations. Differences across rows cannot identify a best drug. [Plot code](plot.py) · [Counts](tables/records.csv) · [Supplementary counts](tables/supplement.csv)

## How did we check the first set of results?

1. [Set the research margins](PLAN.md) before the new outcome extraction. Check whether the right formulation reached people at a tolerated exposure. Look for a functional effect, independent replication and harms. We did not give a biological mechanism credit for missing outcome data.
2. [Screen the registry](SCOPE.md). Across 1,661 randomized registrations with posted results, 354 product trials had possible outcome matches. We documented all 79 matching the initial name list and an outcome. We also examined selected trials beyond that list. The detailed extraction covers 46 comparisons in 43 registrations. This is a selected review.
3. [Recalculate differences](METHODS.md). Independent code reproduced 217 risk intervals and 59 price rows. For a trial with incomplete measurements or follow-up, show what assumptions can change the direction. Account for original allocation, who received treatment, who was assessed and who contributed safety data.
4. [Look for discrepancies](INTEGRITY.md). The cross-check found a functional score outside its own interval in a manuscript, inconsistent flare rates in a registry and a site excluded before unblinding for documented compliance problems. A match between sources can catch transcription errors. It cannot certify the underlying observations.

The [JEPA benchmark](../seaad_jepa/README.md) came first. The learned critic missed real donor profiles more often than simpler alternatives. We therefore based this treatment review on observed outcomes and direct exposure checks. We made no simulated drug-response claims and changed no clinical leaderboard.

[Replay the audit offline](METHODS.md) · [Earlier Alzheimer’s treatment research](../README.md)
