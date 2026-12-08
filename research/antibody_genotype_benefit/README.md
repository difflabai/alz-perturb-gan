# Does APOE ε4 copy number predict clinical benefit from an amyloid antibody?

For people with amyloid-confirmed early Alzheimer’s disease and zero or one APOE ε4 copy, both pivotal trials found slower average clinical decline. For people with two copies, the lecanemab estimate favored placebo and the donanemab estimate favored treatment on the same clinical scale. Both intervals included zero. In this group, the original regimens added about 29 and 37 cases of MRI-detected swelling per 100 treated, respectively. Genotype is more informative for discussing this harm than for predicting how much an individual’s memory or daily function will change. [CLARITY AD](https://doi.org/10.1056/NEJMoa2212948) · [TRAILBLAZER-ALZ 2](https://jamanetwork.com/journals/jama/fullarticle/2807533) · [Frozen analysis plan](PROTOCOL.md)

![Mean clinical slowing and additional imaging-detected swelling by drug and genotype, with 95% intervals](benefit_and_swelling.png)

## What the trials measured

CDR-SB combines cognition and daily function on an 18-point scale. Positive numbers below mean less worsening with treatment than placebo over 18 months for lecanemab and 76 weeks for donanemab. These are exploratory average differences. The trials did not test whether a person would regain lost abilities. Donanemab required amyloid and tau PET eligibility and allowed dosing to stop after amyloid clearance. CLARITY AD required amyloid confirmation and used ongoing intravenous dosing. Neither trial randomized people between drugs.

| APOE ε4 copies | Lecanemab CDR-SB benefit (95% interval) | Donanemab CDR-SB benefit (95% interval) | MRI-detected ARIA-E, active vs placebo |
| --- | ---: | ---: | --- |
| Zero | +0.75 (+0.34 to +1.15) | +0.76 (+0.31 to +1.21) | Lecanemab 15/278 vs 1/286. Donanemab 40/255 vs 2/250. |
| One | +0.50 (+0.22 to +0.79) | +0.73 (+0.40 to +1.06) | Lecanemab 52/479 vs 9/478. Donanemab 103/452 vs 9/474. |
| Two | **−0.28 (−0.89 to +0.34)** | **+0.41 (−0.18 to +1.00)** | Lecanemab 46/141 vs 5/133. Donanemab 58/143 vs 5/146. |

Lecanemab’s centers come from the clinical pharmacology review and its intervals from digitizing FDA slides 17–18. Donanemab’s adjusted differences and score-unit intervals are printed in the FDA pharmacology review, figure 11. The sponsor’s advisory briefing figure 6.8 and the journal supplement show percentages relative to each subgroup’s placebo decline. The absolute clinical comparisons above use actual score differences. [Lecanemab review, PDF page 413](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2024/761269Orig1s001.pdf#page=413) · [FDA slides](https://www.fda.gov/media/169337/download#page=17) · [Donanemab review, PDF page 25](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2024/761248Orig1s000ClinPharmR.pdf#page=25) · [Sponsor plot](https://www.fda.gov/media/179167/download#page=66)

**Did the difference between genotypes replicate?** Comparing the two-copy group with the inverse-variance weighted zero- and one-copy groups gave 0.86 points less CDR-SB benefit on lecanemab (approximate 95% interval 0.20 to 1.52 less). For donanemab it was 0.33 points less (0.98 less to 0.32 more). These calculations assume independent subgroup estimates. Allowing correlations of −0.25 and +0.25 for their shared model covariates preserved the presence of zero in the donanemab intervals and its absence in the lecanemab CDR-SB intervals. Neither trial was powered for this comparison, which is one of multiple subgroup and scale tests. The lecanemab trial stratified on carriage of any ε4 allele. [Individual and weighted comparisons](interactions.csv)

On lecanemab, two-copy estimates favored treatment by 0.53 ADAS-Cog14 points (−1.31 to +2.40) and 1.03 daily-function points on ADCS-MCI-ADL (−0.85 to +2.93). On donanemab, the combined cognition-and-function iADRS difference was +1.01 (−2.38 to +4.40), versus +4.58 and +2.87 for zero and one copy. Restricting donanemab to its overlapping low/medium-tau population gave +0.20 CDR-SB points for two copies, corresponding to 11.9% slower decline (relative interval −26.5% to +50.3%). This subset does not provide independent replication. [Lecanemab outcomes](lecanemab.csv) · [Donanemab outcomes](donanemab.csv) · [Low/medium-tau results](lower_tau.csv) · [Journal supplement 3, eFigure 9](https://pmc.ncbi.nlm.nih.gov/articles/PMC10352931/#associated-data)

**How much does incomplete follow-up matter?** Among all 289 randomized donanemab-trial participants with two copies, week-76 CDR-SB counts were 97/143 on active and 123/146 on placebo. The longitudinal analysis can use earlier visits. In an additional sensitivity calculation, if the unobserved active group averaged 1.27 points worse than modeled and the unobserved placebo group followed its modeled course, the observed 0.41-point advantage would be erased. Equal offsets in opposite directions would take 0.86 points per group. These are algebraic tipping points around the reported estimate. Actual missing scores are unknown. For iADRS, 94 and 119 people supplied week-76 assessments, and the analogous active-only offset was 2.95 points. [Denominators and tipping points](followup.csv) · [Trial tables and supplement](https://jamanetwork.com/journals/jama/fullarticle/2807533)

## What transfers from the first trial?

We fitted ParticleGAN 0.16.2 with the unmodified ALZ Unified v17 formulation to nine group estimates from CLARITY AD. For each of three genotypes, the inputs were three treatment effects divided by their own endpoint’s overall effect. These correlated outcomes are from one set of patients. Four 3,000-update fits used two seeds, primary and challenger settings, and three checkpoints. The forecasts were frozen before the numerical donanemab subgroup results were read. Both drugs’ overall results and the concern about homozygotes were already known. [Frozen forecasts](forecasts.csv) · [ALZ formulation](../replication_priorities/inputs/formulation.json) · [Model checkpoints](checkpoints.csv)

The donanemab subgroup analysis used a natural cubic spline, so the primary comparison uses its matched trial-wide estimate of 0.67 CDR-SB points. The prespecified primary clinical analysis of CDR-SB used a repeated-measures model and gave 0.70 points. We also scored this alternative and a fully external forecast using only lecanemab’s overall benefit of 0.45.

| Forecast given the donanemab spline mean | Mean absolute error over three genotypes | Absolute error in two-copy group |
| --- | ---: | ---: |
| Same benefit for everyone | 0.137 | 0.260 |
| Lecanemab CDR-SB pattern only | 0.399 | 0.827 |
| Average of the three lecanemab scales | 0.224 | 0.353 |
| Halfway between that average and a common benefit | **0.064** | **0.046** |
| ParticleGAN primary | 0.096 | 0.116 |
| ParticleGAN challenger | 0.090 | 0.116 |

For two copies, the primary predicted 0.29 points, the simple halfway rule predicted 0.36 and the trial estimated 0.41. The model missed the required 10% improvement. Weighting by subgroup size or using the trial-wide 0.70 gave the same winner. Without the target-wide effect, primary error was 0.239 versus 0.210 for a common 0.45-point effect. On the combined iADRS endpoint, the unshrunk three-scale average was closest overall, while the primary was closest in the two-copy group by a narrow margin over the challenger. In the overlapping lower-tau CDR-SB analysis the challenger was closest with equal genotype weights and the halfway rule with participant weights. The differences between forecasts are small relative to subgroup uncertainty. These aggregate comparisons do not estimate an individual probability of benefit. [All forecast errors](scores.csv) · [Per-genotype predictions](predictions.csv)

## What matters for an actual treatment decision?

- **There is direct evidence of slower loss of daily function in the EU-indicated population.** For those with zero or one copy, the European lecanemab label reports 0.535 points less CDR-SB worsening and 1.936 points less daily-function loss at 18 months. In its missing-data sensitivity analysis, the donanemab label reports 0.69 points less CDR-SB worsening and 1.46 points less instrumental daily-function loss. The daily-function scales differ. Both analyses reuse participants from the pivotal trials. Europe limits both indications to amyloid-confirmed early disease with zero or one ε4 copy. US indications include early disease without that genotype restriction, and both US labels call for genotype testing to inform the risk discussion. [EU lecanemab](https://www.ema.europa.eu/en/medicines/human/EPAR/leqembi) · [EU donanemab](https://www.ema.europa.eu/en/medicines/human/EPAR/kisunla) · [Label estimates](eu_indicated_population.csv)
- **The higher harm in two-copy carriers is measurable.** For original intravenous lecanemab, excess MRI-detected edema or effusion (ARIA-E) was 28.9 cases per 100 (95% interval 20.3–37.3). For original donanemab titration it was 37.1 per 100 (28.3–45.6). Symptomatic ARIA-E occurred in about 9% and 8% of active two-copy patients respectively. MRI-detected and symptomatic cases overlap. Both trials excluded people with more than four baseline microhemorrhages, among other MRI exclusions. Current US labels require baseline and serial MRI. [Safety counts and intervals](safety.csv) · [US lecanemab label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=9d1ff786-e577-410a-a273-c4d7d0e4e975) · [US donanemab label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=190352d4-ef62-4679-b4fa-e846e2766afa)
- **A safer schedule changes the risk estimate.** The pivotal donanemab trial began at 700 mg every four weeks. Current US dosing starts at 350 mg with staged escalation. A separate randomized schedule comparison found ARIA-E in 5/21 two-copy patients on modified titration and 12/21 on original titration. That small trial measured safety and amyloid change. It leaves the magnitude of the cognitive or functional benefit with the new schedule in this group unresolved. [Randomized titration study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12413699/) · [Prior schedule analysis](../replication_priorities/pretreatment/README.md)
- **Lower plaque clearance does not identify the cause of the clinical difference.** The donanemab reviewer reported modeled steady-state concentrations of 67.4, 68.5 and 65.1 µg/mL for zero, one and two copies on the original schedule. At week 76, 165/190, 247/324 and 55/99 assessed treated patients, respectively, were below 24.1 Centiloids. Those are selected imaging samples. Neither those data nor the model forecasts give a clinical rationale for escalating antibody exposure in two-copy carriers. Direct measurement of cognition, everyday function and symptomatic ARIA with the schedule offered would change the decision. [FDA pharmacology review, PDF pages 26–28](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2024/761248Orig1s000ClinPharmR.pdf#page=26)

## Reproduction

Use the project training environment, Python 3.11, pandas, SciPy, statsmodels, Beautiful Soup, Pillow, Matplotlib and Poppler. Run from this directory. The external figures and trial appendix are manually transcribed. The checks independently read the lecanemab point centers and interval bars, the donanemab sponsor’s percent-slowing markers, the trial safety denominators and published label results. Intervals for differences in proportions use the Newcombe method. External source bytes are verified by SHA-256. Each independent refit checks the model states, saved draws and checkpoint forecasts.

```bash
cache=/tmp/antibody-genotype-data
python -B lecanemab.py "$cache"
for variant in primary challenger; do
  for seed in 22 251; do
    python -B fit.py "$variant" "$seed"
  done
done
python -B fit.py freeze
python -B safety.py "$cache"
python -B evaluate.py
python -B figure.py
```

[Source locations and hashes](sources.json) · [Study protocol](PROTOCOL.md)
