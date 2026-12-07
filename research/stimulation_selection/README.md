# Can task speed identify who benefits from brain stimulation during memory practice?

The 12 people classified as slower across three study visits gained an average of **2.58 more MMSE points** two weeks after bilateral transcranial direct current stimulation (tDCS) than after sham, relative to the start of each period. The corresponding advantage was −0.17 points among the other 12. The difference between these effects was **2.75 points (95% CI −1.18 to 6.68)**. The study leaves open whether an initial slow response identifies people more likely to benefit. A single-visit ParticleGAN rule missed both prespecified thresholds for advancing to independent evaluation. [Original randomized crossover study](https://doi.org/10.1371/journal.pone.0332372) · [Roncero et al., public data, CC BY 4.0](https://zenodo.org/records/17047614) · [Retrospective protocol](PROTOCOL.md)

## What participants experienced

Each participant practiced a one-back memory task under bilateral stimulation, unilateral stimulation and sham, with at least two months between rounds. Seventeen of the 24 completers had Alzheimer’s disease and seven had frontotemporal dementia. All 24 participant IDs linked to the clinical table, and all 24 mean baseline reaction times independently matched its entries to the published precision. The paper reports transient tingling and redness. Everyday independence was outside the study’s outcome set. [Source extraction](source.py) · [Paired data](pairs.csv) · [Workbook field definitions](https://zenodo.org/records/17047614)

| Group or comparison | Two-week cognitive advantage over sham, MMSE points (95% CI) |
| --- | ---: |
| All 24 completers | +1.21 (−0.79 to +3.20) |
| Three-visit slower group, 12 people | +2.58 (+0.12 to +5.04) |
| Three-visit usual-speed group, 12 people | −0.17 (−3.51 to +3.17) |
| Slower on the index visit, 12 people | +2.00 (−0.83 to +4.83) |
| Alzheimer’s disease only, 17 people | +1.59 (−1.19 to +4.36) |

The published within-bilateral test in the slower subgroup reproduces (t = 2.19, 11 degrees of freedom). The direct paired comparison allows for the same person’s sham response. In the slower group the bilateral change was +1.92 points and the sham change was −0.67. Across all participants, the last-session bilateral advantage was −0.17 (−1.61 to +1.27), and the two-week unilateral advantage was +0.83 (−0.62 to +2.28). Fifteen people got faster on the untrained task relative to sham. Twelve of those fifteen had a positive relative cognitive change. The rank correlation between the two changes was 0.15. [All endpoints and intervals](results.json)

![Individual sham-adjusted MMSE changes for each baseline speed group](paired_mmse.png)

Two enrollees with sustained reaction-time improvement and one with disease progression were excluded. To erase the observed overall mean, the three missing paired contrasts would have to average −9.67 points. Their contrasts are unknown. Period-specific baselines allow for shifts between visits, but practice, carryover and disease progression could still modify responses. These estimates describe the 24 completers. [Trial methods and exclusions](https://doi.org/10.1371/journal.pone.0332372)

## What a first visit could establish

The published cutoff of 988.15 ms uses the average of six measurements across all three rounds. Applying the same cutoff to one visit changed the classification for 1, 2 and 6 people in the bilateral, unilateral and sham periods respectively. Eight people changed classification on at least one visit. The primary model used the two pre-stimulation times from the unilateral round, which contributed neither arm of the outcome. Each person’s actual first treatment period is absent from the released data. [Data and group assignments](pairs.csv)

An exploratory sensitivity analysis allowed every assignment of eight people to each starting condition, consistent with the reported balanced group sizes. The slow-only first-visit rule could select **8 to 16 of 24**. Its mean net value could range from **−0.08 to +0.88** cognitive points per completer under the illustrative one-point treatment cost. The range includes decisions both better and worse than offering to everybody (+0.21) or nobody (0). These are bounds over the released margins. Recovering the actual sequence, or additional randomization strata, would narrow them. The calculation holds each participant’s observed period measurements fixed. [Feasible assignments](first_visit.json) · [Independent enumeration and optimization](first_visit.py)

## Did machine learning improve selection?

Each person was held out once. Eighteen other people supplied each fold’s training values and normalization. Both variants used the same ALZ Unified v17 trainer, settings and seeds on the verified ParticleGAN 0.16.2 wheel. Model predictions are two-seed averages. For illustration, the one-point policy offers stimulation when predicted benefit reaches one point and subtracts one point per offer from the observed paired contrast. This is a research measure of cost or burden. Individual patients’ preferences and long-term outcomes were unmeasured. [Formulation](../replication_priorities/inputs/formulation.json) · [Predictions by person](predictions.csv) · [Training archives](weights/)

| Predictor or policy | Held-person mean absolute error, points | Offers / 24 at one point | Mean net value, points |
| --- | ---: | ---: | ---: |
| Zero incremental change | 3.71 | 0 | 0.00 |
| Mean change in training people | **3.64** | 12 | −0.71 |
| Mean by single-visit speed group | 3.81 | 15 | −0.08 |
| Ridge on continuous speed | 3.68 | 17 | −0.29 |
| ParticleGAN primary | 3.68 | 15 | −0.08 |
| ParticleGAN challenger | 3.66 | 17 | −0.29 |
| Offer to everyone | — | 24 | +0.21 |
| Offer to single-visit slower group | — | 12 | +0.50 |

Primary mean errors at 750, 1,500 and 3,000 updates were 3.66, 3.71 and 3.68 points. Compared with the best simple benchmark on each measure, final error was 0.04 points higher and net value was 0.58 points lower. The protocol required a 0.25-point improvement on both. The modest sample and publication-informed threshold limit precision even for the simple rules. A replication would need a single pretreatment measure collected before randomization, prospectively recorded functional outcomes, and follow-up long enough to distinguish temporary test gains from durable benefit. [Policy results at all three costs](results.json)

## Independent trials

In a four-arm home-delivered trial of 41 people with mild cognitive impairment attributed to Alzheimer’s disease, the incremental MMSE change for active stimulation versus sham when both groups received cognitive training was −0.37 points immediately and +0.82 points one month later. The observed follow-up means differed by +1.11 points (unadjusted Welch 95% CI −0.55 to +2.77, 11 versus 9 people). Without cognitive training, the corresponding differences in change were +2.35 and +2.73 points. The one-month difference of these two stimulation effects was −1.91 points. The largest improvement from baseline in the combined arm alone cannot establish synergy. The investigators reported no adverse events during the trial. [Meléndez et al., Tables 1 and 3](https://doi.org/10.1186/s12877-026-07481-z) · [Independent table calculations](external.json)

A separate 26-week mild Alzheimer’s trial randomized 120 people, with global cognition available in 53 per group. The active-minus-sham difference in mean change was −0.38 K-MMSE points (p = 0.402). Instrumental daily activities worsened in both groups, by 0.79 and 1.25 points respectively (p = 0.338 for the difference). In the published 106-person event table, 33 people in each arm had an adverse event. Three serious events in the active arm were judged unrelated to the device. The different regimens, patient groups and follow-up periods limit direct comparison. Neither independent trial validates the Montreal speed cutoff. [Yang et al., Tables 2 and 3](https://doi.org/10.3389/fneur.2026.1749559)

## Reproduction

Use Python 3.11, NumPy 1.26.4, SciPy 1.16.0, openpyxl 3.1.5, PyTorch 2.14.1, ParticleGAN 0.16.2 and Matplotlib. Run from this directory. Source extraction checks the published workbook hash. Each refit verifies the latest PyPI wheel and compares all archived arrays, including the final generator, critic, prior and standardized draws.

```bash
python source.py
for variant in primary challenger; do
  for seed in 22 251; do
    for fold in 0 1 2 3; do
      python fit.py "$variant" "$seed" "$fold"
    done
  done
done
python score.py
python first_visit.py
python figure.py
```

To reproduce the independent trial calculations, save the MCI and mild Alzheimer’s JATS files and run `python external.py mci.xml mild-ad.xml`. [MCI trial XML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13196231/fullTextXML) · [Mild Alzheimer’s trial XML](https://www.frontiersin.org/journals/neurology/articles/10.3389/fneur.2026.1749559/xml/nlm)
