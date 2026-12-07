# How many people still have communication difficulties after receiving hearing care?

In ACHIEVE, **140 of 409** assessed hearing-care recipients (34.2%) and **308 of 412** health-education controls (74.8%) reported communication difficulty at three years. Both groups began with about 69% reporting difficulty. An early reassuring assessment would have missed some later needs. At least **24 of those 140** hearing-care recipients had scored below the difficulty threshold at six months. Providing hearing care has a measurable communication benefit. A service still needs a way to find people whose difficulties persist or return. The trials did not test whether a particular follow-up schedule improves outcomes. [ACHIEVE communication study, Figure 3 and Table 2](https://doi.org/10.1111/jgs.19185) · [Supplemental counts, Table S2](https://pmc-oa-opendata.s3.amazonaws.com/PMC11637286.1/JGS-72-3784-s001.pdf)

## What the counts tell a hearing service

The Hearing Handicap Inventory for the Elderly screening version (HHIE-S) asks ten questions about social and emotional effects of hearing loss. Scores range from 0 to 40. Ten or more indicates at least mild-to-moderate communication difficulty. ACHIEVE compared audiologist-led hearing care, including hearing aids and counseling, with an active health-education program in US adults aged 70–84 with hearing loss and without substantial cognitive impairment. The hearing outcome was self-reported in an open-label trial. At year three the adjusted difference in change was 9.5 HHIE-S points in favor of hearing care (95% CI 8.0–11.0). The between-arm difference was also present at six months, one year and two years. [ACHIEVE trial](https://pubmed.ncbi.nlm.nih.gov/37478886/) · [Communication analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC11637286/)

![Communication difficulty at four visits after randomization, with the frozen year-three ParticleGAN predictions](communication.png)

- **Who could an early screen miss?** The hearing arm's analytic cohort had 461 participants. At six months 345 scored below 10. At year three 140 scored at least 10. The overlap must contain at least 345 + 140 − 461 = **24 people**, or 17.1% of the documented late cases. If a service followed only the 99 people with documented difficulty at six months, it could reach at most 99 of the 140, missing at least 41. The second calculation includes people whose six-month score was missing. Exact personal trajectories require linked visits.
- **Was any recovery actually documented?** At baseline, 319 hearing-care recipients scored at least 10. At year three, 269 scored below 10. At least **127** moved across that threshold in the favorable direction. The control group had at most 104 such documented transitions. This establishes improvement in self-reported communication for some participants. Individual change in memory or independence requires separate measurement.
- **How much can missing assessments change the comparison?** ACHIEVE randomized 490 to hearing care and 487 to education. At year three, even assigning every unobserved hearing-arm record to difficulty and every unobserved control record to no difficulty gives 221/490 versus 308/487, a difference of **18.1 percentage points** in favor of hearing care. The opposite assignments give 50.1 points. These are extreme allocations for the observed study sample. They do not estimate outcomes after death or give a sampling confidence interval. The main paper's Table 1 gives 142 hearing recipients below threshold at baseline. The supplement transposes that count to 124 while printing 30.8%. The main table reconciles with the 461-person denominator. [Trial tables and supplement](https://pmc.ncbi.nlm.nih.gov/articles/PMC11637286/) · [Counts and overlap calculations](results.json)

## Did an early model forecast later need?

Four fits used ParticleGAN 0.16.2 and the exact ALZ Unified v17 formulation, both ALZ settings and seeds 22 and 251. Each fit used 3,000 updates with the common ALZ trainer. Its only training input was the six-month event count in each randomized arm. At each checkpoint we decoded draws above zero as HHIE-S ≥10. Each final probability averages 4,096 draws per arm per seed. The source has 876 assessed people. Draws and later visits add no independent source participants. The reports were public and their main outcomes known before the protocol. The input, method and fitted states were committed before comparative scoring. [Protocol](PROTOCOL.md) · [Source counts](development.json) · [ALZ formulation](../replication_priorities/inputs/formulation.json)

| Forecast from month six | Hearing care | Education | Year 1 Brier | Year 2 Brier | Year 3 Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| ParticleGAN primary | 27.58% | 64.06% | 0.20107 | 0.21303 | 0.21480 |
| ParticleGAN challenger | 27.55% | 64.10% | 0.20105 | 0.21303 | 0.21477 |
| Source arm rate | 22.30% | 65.05% | 0.19946 | 0.21370 | 0.21868 |
| Jeffreys-smoothed arm rate | 22.36% | 65.01% | 0.19947 | 0.21367 | 0.21864 |
| Pooled arm rate | 43.38% | 43.38% | 0.24540 | 0.24637 | 0.26043 |

Lower participant-weighted Brier error is better. At year three, the primary underestimated the number reporting difficulty by 6.7 per 100 assessed in hearing care and 10.7 per 100 in education. Raw arm rates underestimated by 11.9 and 9.7. The primary gained 0.00388 over raw, short of the required 0.005, and the challenger did slightly better. This later-visit test shares participants with training. [All scores, error ranges and checkpoints](results.json)

## What transferred to Baltimore?

**Pilot.** The immediate group in the 15-person randomized HEARS pilot received low-cost amplification and communication instruction. Six of eight improved at three months. Five of those six still scored at least 10, and **seven of the eight** had residual difficulty overall. A 30-point improvement from 40 to 10 illustrates why a large improvement and ongoing difficulty can coexist. In the delayed arm the figure shows results *after* participants later received amplification. Only one of those seven then scored at least 10. The concurrent three-month untreated visit is reported separately. Its published baseline scores, follow-up quartiles and change-score variability constrain the untreated count. Using the mean and SD of paired changes and the visit median permits six or seven events. Standard linearly interpolated quartiles narrow that to six. With six, the primary's Brier error was 0.32887 versus 0.36215 for raw and 0.30294 for the pooled forecast. The pilot is too small to choose a service forecast. [Pilot, Figure 2 and Tables 3–4](https://pmc.ncbi.nlm.nih.gov/articles/PMC5881797/) · [Plotted pairs and source measurements](external.json)

**Larger trial.** Community health workers delivered the Baltimore HEARS intervention in up to two hours. At three months, the estimated difference in HHIE-S change was 12.98 points in favor of immediate amplification over waiting (95% CI 10.42–15.51). The study reported no intervention-related adverse events. In a prespecified subgroup reported in a conference abstract, communication also improved among people who screened positive for cognitive impairment, with an estimated benefit of 13.92 points (95% CI 10.86–16.84). This is a communication result within the same trial. [Randomized trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC9856971/) · [Cognitive subgroup](https://pmc.ncbi.nlm.nih.gov/articles/PMC11689604/)

At follow-up the two arms each had 70 HHIE-S scores, with mean (SD) 7.9 (9.2) and 21.0 (9.1). These averages do not identify how many people scored ≥10. Integer histograms on the even 0–40 scale compatible with the rounded summaries allow 5–43 cases in hearing care and 48–70 in controls. Conservative constraints from the published box plots narrow the ranges to **17–35 of 70 versus 52–70 of 70**. Those limits cover multiple quartile conventions and omit extra shape information from the violin plots. Across these allocations, primary minus raw Brier error ranges from −0.01227 to +0.00383. The ranking can reverse even when both quartile conventions produce the plotted values and the extreme scores coincide with the whiskers. Two example frequency tables give primary minus raw errors of +0.00218 and −0.01138. These are constructed examples consistent with the printed summaries. The external study cannot establish the required improvement. Even allowing all missing outcomes to favor control, the conservative risk comparison still favors hearing care by at least 16.1 points in this sample. [Primary Table 2 and Figure 2](https://jamanetwork.com/journals/jama/fullarticle/2799655) · [Count constraints](bounds.py) · [Two compatible frequency tables](compatible_examples.json)

## Does hearing care prevent dementia or preserve independence?

| Randomized comparison | What was measured |
| --- | --- |
| ACHIEVE, 977 US adults | Overall three-year change on the global cognitive score differed by 0.002 SD (95% CI −0.077 to +0.081). The prespecified recruitment-group analysis found 0.191 SD less decline in the higher-risk ARIC cohort, versus −0.061 SD in newly recruited volunteers (interaction p=0.010). [Trial](https://pubmed.ncbi.nlm.nih.gov/37478886/) |
| CHOICE, 703 adults in Shanghai starting with mild cognitive impairment and moderate-to-severe hearing loss | At two years, 3.09% versus 4.74% reached dementia-level impairment (global Clinical Dementia Rating ≥1). The reported risk difference was −2.07 points (95% CI −4.74 to +0.61). A prespecified secondary outcome favored hearing aids for return to CDR 0, 15.34% versus 2.36%, reported difference +12.00 points (95% CI +8.79 to +15.21). Assessors were masked, 610 completed follow-up and no study-related adverse events were reported. This is recovery on a clinical rating from a measured baseline deficit. Its durability and effect on dementia incidence remain open. [CHOICE trial](https://pubmed.ncbi.nlm.nih.gov/42804222/) |
| TACT, 58 UK adults with mild cognitive impairment and hearing loss | At six months, 24/29 offered the intervention were fitted with aids versus 6/29 controls. Of those assessed, 13/24 versus 3/23 used them at least four hours daily. The estimated effects were +1.2 on ACE-III cognition (95% CI −1.9 to +4.2) and −0.1 on instrumental daily activities (−0.3 to +0.2). One participant reported aid-related itching. This was a feasibility trial. [TACT, Tables 2–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC11747994/) |
| SENSE-Cog, 252 adults with mild-to-moderate dementia | A combined hearing and vision rehabilitation program gave a 36-week DEMQoL difference of +0.18 points (95% CI −2.13 to +2.30). Nine participants had mild related or possibly related adverse effects, including device discomfort. The study cannot isolate the hearing component. [SENSE-Cog trial](https://pubmed.ncbi.nlm.nih.gov/39389083/) |

## Next independent evaluation

HEARS-NPS is testing community hearing care in people with Alzheimer’s disease or related dementias and their care partners, with a six-week delayed-treatment control. On December 7, 2026 the registry listed recruitment underway, with no posted results. Its primary outcome is caregiver distress linked to neuropsychiatric symptoms. HHIE-S is secondary. The primary model's frozen six-week extrapolation is 27.58% with difficulty after immediate hearing care and 64.06% in the delayed arm. Score the patient-reported HHIE-S only if arm-specific threshold counts and denominators are published for the visit before crossover. Different care settings, cognitive status and follow-up length make this a demanding test. [Trial registry](https://clinicaltrials.gov/study/NCT06930560) · [Frozen estimates](results.json) · [Scorer and input definition](future.py)

## Reproduce

Use the shared Python 3.11 CPU training environment. The published ParticleGAN wheel version and source files are checked at each refit. NumPy and SciPy (including HiGHS mixed-integer optimization), Matplotlib, Requests, Beautiful Soup, lxml, Pillow and Poppler are used for the analysis, source readings and figure. The source check reads the ACHIEVE supplement, a copy of the Baltimore pilot's original Figure 2 and an educational reprint of the larger HEARS trial's original Figure 2. Local artifacts preserve the measurements and forecasts. The commands below verify them. [Training requirements](../replication_priorities/risk_readout/requirements.txt) · [Source verification](sources.py)

```sh
for setting in primary challenger; do
  for seed in 22 251; do
    python -B research/hearing_care/fit.py "$setting" "$seed"
  done
done
python -B research/hearing_care/sources.py
python -B research/hearing_care/score.py
python -B research/hearing_care/figure.py
python -B research/build.py --check
```

For a future HEARS-NPS release, supply the fields in `future.py`'s `DEFINITION`, a source reference, and integer pairs `randomized`, `assessed` and `events` ordered immediate then delayed. Run `python -B research/hearing_care/future.py PATH.json`.
