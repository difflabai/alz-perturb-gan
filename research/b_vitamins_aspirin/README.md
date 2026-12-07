# Can aspirin use identify people with mild cognitive impairment who benefit from B vitamins?

**Aspirin use does not yet identify a group with a reproducible cognitive or functional benefit from B vitamins.** In two trials combined, 12/157 supplement recipients and 21/149 placebo recipients who did not use aspirin worsened on the global Clinical Dementia Rating (CDR) over two years. That is 6.5 fewer per 100 rated, with a 95% interval from 0.6 more to 13.7 fewer. Among aspirin users the estimate went the other way. The pooled publication includes both original trials. Neither a second independent aspirin-stratified estimate of worsening nor a benefit on everyday independence was established. These data give no basis for changing prescribed aspirin. The treatment question here concerns cognitive decline in mild cognitive impairment (MCI). Treatment of a diagnosed vitamin deficiency is a separate indication. [Pooled Tables 2–4](https://pmc.ncbi.nlm.nih.gov/articles/PMC12275523/) · [Frozen protocol](protocol.md)

## What each trial measured

| Two-year outcome | Placebo | B vitamins | Interpretation |
| --- | ---: | ---: | --- |
| Hong Kong, global CDR worsened | 9/114 | 11/116 | 1.6 more per 100 on vitamins (95% interval 6.0 fewer to 9.2 more) |
| Hong Kong, global CDR improved | 9/114 | 17/116 | 6.8 more per 100 improved (−1.6 to +15.2) |
| Oxford, CDR of zero at follow-up | 40/95 | 48/96 | 7.9 more per 100 scored zero (−6.1 to +21.5). This measures final status and includes people who began at zero. |
| Pooled aspirin nonusers, worsened | 21/149 | 12/157 | 6.5 fewer per 100 worsened (−0.6 to +13.7 for benefit) |
| Pooled aspirin users, worsened | 4/67 | 5/59 | 2.5 more per 100 worsened (−13.0 to +7.2 for benefit) |
| Pooled aspirin nonusers, improved | 21/149 | 36/157 | 8.8 more per 100 improved (+0.1 to +17.4) |
| Pooled aspirin users, improved | 13/67 | 8/59 | 5.8 fewer per 100 improved (−18.6 to +7.6) |

CDR uses an informant and cognitive and everyday activities to assign a global severity rating. It differs from the sum of the six domain scores (CDR sum of boxes). Oxford’s final counts are uniquely implied by its arm denominators and published percentages on page 597. The global ratings in these trials do not establish conversion to Alzheimer’s disease or preservation of independent living. [Hong Kong Tables 3 and 4](https://www.clinicalnutritionjournal.com/article/S0261561419331322/pdf#page=6) · [Oxford Table 1 and page 597](https://www.mrcbndu.ox.ac.uk/sites/default/files/pdf_files/de%20Jager%20Int%20J%20Geriatr%20Psychiatry%202012.pdf) · [Pooled Table 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC12275523/)

In Hong Kong, 279 adults aged at least 65 with MCI and homocysteine at least 10 µmol/L were assigned daily folic acid (400 µg) plus methylcobalamin (500 µg), or placebo. Median tablet adherence was at least 97% in each arm. On treatment the mean homocysteine fell from 13.8 to 9.3 µmol/L. CDR sum of boxes worsened by 0.36 points on vitamins and 0.22 on placebo. The primary comparison and the two-year memory result were inconclusive. An adjusted subgroup analysis found worse sum-of-boxes response with vitamins among aspirin users, with an aspirin-by-treatment interaction at two years (P=0.005). Baseline aspirin users had more vascular disease and were more likely to take statins. Three deaths and three terminal illnesses were among the reasons for withdrawal. The study supplies insufficient information on harms by aspirin stratum. [Hong Kong trial](https://doi.org/10.1016/j.clnu.2019.11.005)

In Oxford, 266 adults aged at least 70 with MCI started daily folic acid (800 µg), cyanocobalamin (500 µg) and B6 (20 mg), or placebo. The overall clinical and memory results did not establish benefit. In the highest baseline homocysteine quartile (at least 13.1 µmol/L), 58.3% on vitamins and 28% on placebo ended with CDR zero. The trial also reported a memory signal above its median homocysteine. The Hong Kong trial did not reproduce that homocysteine interaction. Oxford’s original imaging study found similar serious adverse event rates across arms. In the pooled MRI subset of 262 people, annual whole-brain atrophy averaged 0.73% on treatment versus 0.96% on placebo (P=0.003). The aspirin-by-treatment interaction for atrophy was inconclusive (P=0.276). [Oxford cognitive outcomes](https://doi.org/10.1002/gps.2758) · [Oxford MRI and safety](https://pubmed.ncbi.nlm.nih.gov/20838622/) · [Pooled clinical and MRI results](https://pmc.ncbi.nlm.nih.gov/articles/PMC12275523/)

## Does the aspirin signal hold up?

The difference in observed worsening benefit between nonusers and users was **9.0 per 100** (approximate 95% interval −2.5 to +20.4). For improvement it was 14.7 per 100 (−0.8 to +30.2). The publication reported adjusted aspirin interactions for the global rating (P=0.038) and sum of boxes (P=0.009), with no significant interaction for memory or executive function. Its adjusted models and our unadjusted binary risk differences answer different questions. Only 432/545 participants contributed a pooled global change. If all missing outcomes can vary, the worsening benefit among nonusers ranges from 16.5 more to 27.0 fewer cases per 100 assigned. These missing-outcome bounds describe this sample. The arm-difference sampling intervals above use Newcombe’s method, and the interaction sampling intervals use independent group variances. [Pooled tables](https://pmc.ncbi.nlm.nih.gov/articles/PMC12275523/) · [All estimates and denominators](results.json)

The original Oxford paper reports 95 placebo and 96 vitamin recipients with a final CDR. Hong Kong reports 114 and 116 global changes. This gives 209 and 212 ratings by arm, while the pooled analysis reports 216 in each. Hong Kong’s original table lists changes of −0.5, 0 or +0.5. The pooled study groups changes by sign. The papers do not identify the 11 additional records or their changes. We therefore kept the Oxford head counts and the pooled table separate. Even if Hong Kong contributed exactly its original outcomes to the pooled table, there are allocations consistent with every pooled outcome category and both sites’ arm-by-aspirin enrolment in which the Oxford contribution gives opposite aspirin interactions (from −4.1 to +47.2 per 100 for worsening). The saved examples are hypothetical allocations. Independent replication would require each trial’s 24-month change counts by baseline aspirin and assigned treatment, including the disposition of unrated participants. [Oxford results](https://doi.org/10.1002/gps.2758) · [Hong Kong results](https://doi.org/10.1016/j.clnu.2019.11.005) · [Feasible allocations](results.json)

## What ParticleGAN added

Eight source-only fits used ParticleGAN 0.16.2, the ALZ Unified v17 primary and challenger, seeds 22 and 251, 3,000 updates and 4,096 draws per arm. Training checked the installed package against the current PyPI wheel and the original ALZ formulation hash. Hong Kong published only arm-level counts for global CDR change. The development inputs and model state were frozen before Oxford scoring. Both variants assigned the same event probability to the two arms in every fit. Averaging the primary seeds gave a 5.85% worsening probability per arm and a 9.70% improvement probability per arm. No model could estimate an aspirin interaction from these inputs. [Development counts](hong_kong.json) · [ALZ specification](../replication_priorities/inputs/formulation.json) · [Frozen fits](fits/)

**The simple Hong Kong improvement rate beat both model variants in Oxford even without exact individual transitions.** Of the 113 placebo and 110 vitamin visit completers in Oxford, 82 and 80 began with CDR at least 0.5. At most 31 and 30 could therefore have started at zero. At follow-up, 40 and 48 rated zero. At least 9 placebo and 18 vitamin recipients must have improved, giving at least 27/191 (14.1%) across arms. The Hong Kong overall rate of 26/230 (11.3%) is closer to every admissible Oxford rate than either ParticleGAN estimate (9.7%, 9.9%). The primary model’s per-person improvement Brier loss exceeds the overall-rate baseline by at least 0.00116. The available data leave their ordering on worsening uncertain. Generated draws add no clinical observations. [Oxford Table 1 and page 597](https://doi.org/10.1002/gps.2758) · [Paired score bounds](results.json)

A separate sensitivity assumes every original global change remained identically classified in the pooled data and all 11 extra ratings were additions. Allocating those additions across the categories leaves 9–16 original Oxford placebo worsenings and 2–6 vitamin worsenings. The corresponding Oxford benefit would be 3.2–14.8 fewer per 100 across aspirin groups, compared with 1.6 more per 100 in Hong Kong. Even this favorable assumption leaves the audit’s five-per-100 threshold unresolved. Under the same assumption Oxford improvement counts would be 18–25 and 23–27. The simple pooled Hong Kong forecast still beats both variants for improvement. These ranges express uncertainty about the records before accounting for sampling uncertainty. [Count and score bounds](results.json) · [Independent checks](verify.py)

## Reproduce

Use the repository’s [ALZ training requirements](../replication_priorities/risk_readout/requirements.txt) for fitting. The evaluator uses NumPy and statsmodels. Run from this directory with the archived inputs. The fit command compares each refitted network state and draw count with the archive. It checks the PyPI release at runtime.

```sh
for endpoint in worsened improved; do
  for variant in primary challenger; do
    for seed in 22 251; do
      python fit.py "$endpoint" "$variant" "$seed"
    done
  done
done
python evaluate.py
python verify.py
```
