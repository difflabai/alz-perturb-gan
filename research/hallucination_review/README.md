# Do hallucinations identify who benefits from continuing risperidone?

A quiet medication review can follow a genuine treatment response. Among Alzheimer’s patients whose symptoms improved on risperidone and who had **no hallucinations at review**, 21/35 relapsed within 16 weeks of switching to placebo, compared with 19/60 who continued. The symptoms that originally caused distress and the response to treatment belong in the review. Neither the estimates below nor the model establish who can safely stop. [ADAD randomized trial](https://pubmed.ncbi.nlm.nih.gov/23075176/) · [Symptom analysis, table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC5378647/) · [Retrospective protocol](PROTOCOL.md)

![Relapse counts and Wilson intervals by symptom timing in ADAD and the published Alzheimer subgroup relapse curves from HARMONY](relapse.png)

## What would symptom-guided continuation change?

ADAD treated 180 people with Alzheimer’s disease and psychosis or agitation for 16 weeks with open-label risperidone (mean dose 0.97 mg/day). The randomized phase included 110 responders. Response required both a reduction of at least 30% in core symptoms and a clinician rating of much or very much improved. In the first 16 weeks after randomization, 23/70 continuing risperidone and 24/40 switching to placebo experienced the trial relapse endpoint. It included substantial worsening of agitation or psychosis, with death or adjudicated imminent relapse before dropout also counted under the trial rules. It measures a different outcome from preserving daily function or long-term survival. [ADAD methods and outcomes](https://pmc.ncbi.nlm.nih.gov/articles/PMC3490406/)

| Which responders would continue? | Continued per 100 | Estimated relapses per 100 at 16 weeks | Extra relapses per 100 versus continuing all, with 95% interval |
| --- | ---: | ---: | ---: |
| All | 100 | 33.0 | Reference |
| Only those with hallucinations **before treatment** | 39.1 | 44.2 | +11.1 (−3.7 to +25.9) |
| Only those with hallucinations **at review** | 13.6 | 57.3 | +24.5 (+7.0 to +41.5) |
| None | 0 | 59.0 | +26.0 (+7.4 to +44.3) |

These are projected policies, estimated by applying the randomized arm risks within each symptom group to all 110 responders. We standardized each symptom-based rule against continuing all using the same symptom classification. The first and last rows use pretreatment weights. Using review-time weights gives 32.8 relapses per 100 with universal continuation and 60.0 with universal withdrawal. Intervals resample within the four arm-by-symptom cells, holding their sizes fixed. We did not assign people to these decision rules or combine the two time points as independent groups. [Source counts before treatment](development.csv) · [Counts at review](review.csv) · [Policy estimates](results.json)

A rule using pretreatment hallucinations would spare about 61 continuations per 100 responders. The point estimates imply that extending treatment to those without pretreatment hallucinations would require **5.5 additional continuations per additional relapse prevented**, versus 2.6 among those with hallucinations. This ratio is unstable when the risk difference approaches zero. For an illustrative decision that charges a fixed burden per continuation, the pretreatment rule has the best observed balance among the four possible symptom-based policies when the burden is equivalent to **18.3 to 38.0 relapses per 100 continuations**. The study did not measure people's preferences or establish that a single burden applies to everyone.

The estimated absolute benefit of continuation was 38.0 percentage points with pretreatment hallucinations (13/17 on withdrawal vs 10/26 on continuation), and 18.3 points without them (11/23 vs 13/44). The difference between treatment effects was **+19.7 points** (conditional bootstrap 95% interval −17.6 to +56.1). Only 18 people had severe pretreatment hallucinations, with 10/11 and 4/7 relapses in the two arms. The original time-to-event analysis associated severe presenting hallucinations with relapse, but the reported interaction tests did not establish a hallucination-specific treatment effect. The symptom analysis examined multiple domains after the main trial. [Post hoc symptom study](https://pubmed.ncbi.nlm.nih.gov/27855483/)

Only 15 people had hallucinations at review, compared with 43 before treatment. Of the 24 people who relapsed after withdrawal, 13 had presented with hallucinations and only three had them at review. The published margins prove that **at least 10 and at most 13 of the 24** had presenting hallucinations which were absent at review. Between zero and three went the other way. These sharp bounds allow every compatible pairing of the two symptom histories within the same arm and outcome. They do not identify whose relapse was preventable. [Linked-count bounds](results.json)

## What the machine-learning test added

We fit ParticleGAN 0.16.2 using both ALZ Unified v17 settings, two seeds and all 3,000 updates. Each of eight distinct held-out configurations removes one real participant with a specific randomized arm, symptom category and outcome. Everyone with those same three values has the same remaining training counts. Weighting each held-out prediction by the observed cell count reproduces exact leave-one-person-out prediction across 110 people without synthesizing patient histories. Four additional full-source fits supported the external forecast. The signed readout counts draws above the binary midpoint, and a clipped continuous mean checks sensitivity. [Frozen full-source forecasts](https://github.com/difflabai/alz-perturb-gan/tree/f918099/research/hallucination_review) · [Exact ALZ settings](../replication_priorities/inputs/formulation.json)

| Leave-one-person-out forecast | Individual Brier error, lower is better |
| --- | ---: |
| Overall relapse rate | 0.24922 |
| Presenting symptom alone | 0.24624 |
| Treatment arm alone | 0.23629 |
| Observed arm-by-symptom rates | 0.23611 |
| Arm-by-symptom rates shrunk toward the arm mean | 0.23493 |
| Additive logistic regression using arm and symptom | 0.23387 |
| Primary ParticleGAN, signed readout | 0.23534 |
| Challenger ParticleGAN, signed readout | 0.23491 |
| Primary / challenger, clipped continuous sensitivity readout | 0.23383 / 0.23338 |

The additive regression scored best among the prespecified primary readouts and references. The continuous challenger sensitivity analysis had the lowest numerical loss overall, improving on regression by 0.00050. Neither signed model met the prespecified requirement to beat every reference. The held-out people all came from ADAD, and their training sets overlap, so these small differences require an independent responder cohort.

For the full training cohort, the primary forecast about 44.7% on continued treatment in either symptom group, 44.8% on withdrawal without presenting hallucinations and 70.3% on withdrawal with them. At the 10- and 20-point benefit thresholds the model would continue only people with pretreatment hallucinations. At 30 points it would stop everyone. Direct trial rates would continue everyone at 10 points and just the presenting-hallucination group at 20 and 30. The model and the clinical comparison disagree about the incremental value of treating people without hallucinations. [Threshold decisions](results.json)

## Does the estimate transfer to another treatment?

HARMONY tested **pimavanserin** in responders with dementia-related psychosis. Its interim post hoc Alzheimer subgroup on 34 mg included 57 on continued drug and 59 on placebo. The groups had six and 14 recorded relapses, respectively. Accounting for censoring, the published curves imply **14.5% vs 25.7% relapse at 16 weeks**, or about **1.09 additional weeks before first relapse** over 16 weeks for continuation. The trial’s subgroup hazard ratio was 0.47 (95% CI 0.179 to 1.214). The parent trial stopped early for efficacy in the combined dementia population. At the interim cutoff, 24 and 21 of the Alzheimer subgroup were still ongoing. The up-to-26-week crude proportions (10.5% vs 23.7%) answer a different question from fixed-time estimates. The curve area assumes censoring is non-informative. [Author poster, tables 2–3 and figure 3](https://acadia.com/en-us/pdf/healthcare-professionals/scientific-publications/congress-materials/2022_AAIC_Cummings_HARMONY_ADP_ES_Pos.pdf) · [Parent trial](https://doi.org/10.1056/NEJMoa2034634) · [Extracted curves](harmony.json)

The full primary model forecast **at least 44.7% on continuation and 44.8% on withdrawal** at any possible prevalence of pretreatment hallucinations. Even those minimum estimates exceeded the HARMONY 16-week estimates by 30.2 and 19.1 points. Empirical ADAD cell rates also overpredicted both arms at every prevalence. HARMONY accepted hallucinations or delusions, had different response and relapse definitions and involved another drug. The subgroup report gives no linked presenting-hallucination, treatment and outcome counts. It tests absolute risk transfer and cannot validate symptom-guided risperidone withdrawal. The dose-restricted safety population differed from the interim efficacy population. Serious treatment-emergent events occurred in 3/63 on pimavanserin and 2/67 on placebo, with one and zero deaths, respectively. The US indication is Parkinson’s disease psychosis. The label carries a boxed mortality warning for older patients with dementia-related psychosis. [Subgroup poster](https://acadia.com/en-us/pdf/healthcare-professionals/scientific-publications/congress-materials/2022_AAIC_Cummings_HARMONY_ADP_ES_Pos.pdf) · [Current FDA label](https://www.accessdata.fda.gov/drugsatfda_docs/label/2026/210793s014lbl.pdf)

## What is known about longer-term care?

The UK DART-AD trial enrolled care-home patients taking antipsychotics, without requiring a recent demonstrated response. At six months the between-group global cognitive difference on the Severe Impairment Battery was small and uncertain (−0.4 points for continuation, 95% CI −6.4 to +5.5). Daily living scores favored withdrawal by 1.7 points (−1.2 to +4.6), and verbal fluency favored withdrawal by 4.5 (1.7 to 7.3). Among the 59 with 12-month behavioral assessments, continued treatment had better overall Neuropsychiatric Inventory scores by 10.9 points (1.7 to 20.1). The subgroup interaction for entry symptom severity was uncertain (p = 0.2). The trial assigned 165 participants, and 128 started their assigned treatment. Estimated survival at 12 months among starters was 70% on continuation vs 77% on placebo. The follow-up reported 46% vs 71% at 24 months and 30% vs 59% at 36 months. These estimates concern original assignment to a 12-month regimen with a mix of drugs. They cannot supply the mortality difference for the 16-week ADAD responders. [DART-AD cognition, function and behavior](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.0050076) · [Survival follow-up](https://pubmed.ncbi.nlm.nih.gov/19138567/)

In the independent Norwegian BEDNURS trial, 23/27 people assigned to discontinue their long-term antipsychotic were still off it at four weeks. Behavioral scores stayed stable or improved in 18/27 assigned withdrawal and 24/28 assigned continuation. This short study of established care-home users did not require demonstrated response to the prescribed drug. The earlier 20-person haloperidol responder pilot had 8/10 relapses after withdrawal and 4/10 on continuation over 24 weeks. Neither comparison contains an independent validation of a risperidone treatment rule using the two symptom histories. [BEDNURS](https://pubmed.ncbi.nlm.nih.gov/18306150/) · [Haloperidol pilot](https://pmc.ncbi.nlm.nih.gov/articles/PMC3685500/)

The next study should retain responders both with and without pretreatment hallucinations. Randomize a supervised withdrawal comparison, record the original and current symptoms, and measure recurrence alongside falls, motor effects, cognition, daily activity, caregiver distress and survival in the same people. A treatment-by-symptom interaction replicated with tolerable harms would change the selection decision. With the current data, the clearest implication for review is to document what improved and monitor for recurrence when medication changes.

## Reproduce

The analysis uses the [shared risk-readout environment](../replication_priorities/risk_readout/requirements.txt), SciPy and Matplotlib. The source-poster extraction uses PyMuPDF. The default fit command repeats training and compares every saved array. The source and forecast stages run independently of the target results.

```sh
python -B research/hallucination_review/sources.py
python -B research/hallucination_review/freeze.py
python -B research/hallucination_review/poster.py
python -B research/hallucination_review/replay.py
python -B research/hallucination_review/score.py
python -B research/hallucination_review/figure.py
for fold in full 0 1 2 3 4 5 6 7; do
  for variant in primary challenger; do
    for seed in 22 251; do
      python -B research/hallucination_review/fit.py "$fold" "$variant" "$seed"
    done
  done
done
```
