# Did longer predictions find medicines that preserved daily skills?

**Two of our four picks showed slower decline in daily life. They were the only two of 39 drugs with that signal in our trial set.** Reading more of Google’s CellGemma output put resveratrol first and brought galantamine back into fourth place. Both results came from secondary measures. Fourteen drugs still lack a clear answer. This was a retrospective test on published trials.

**Why the second pick matters.** Even at 100 mg, about 14 more people per 100 left after an adverse event on semagacestat than on placebo. [Check all four picks](COMPLETION.md).

**The ranking is unsafe to use for treatment decisions.** Semagacestat ranked second. Its trial found worse function at the higher dose. Removing repeated genes from the model’s output also replaced all four choices. We found no new use for these drugs.

![Two signals. Resveratrol ranked first with either tissue input. ParticleGAN moved galantamine from fifth to fourth. Semagacestat and lanabecestat ranked second and third.](../../../docs/daily-skills.svg)

## What happened to people?

| Our rank | Treatment | Change in daily skills compared with placebo |
|---:|---|---|
| 1 | Resveratrol | Scores fell **6.3 vs 9.2** points in a [one-year safety trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC4626244/). The difference favored resveratrol (p = 0.03). |
| 2 | Semagacestat | At 100 mg, scores fell **10.13 vs 8.76** points by week 76 in the [registry](https://clinicaltrials.gov/study/NCT00594568?tab=results). No clear benefit. In the [paper’s separate analysis](https://pubmed.ncbi.nlm.nih.gov/23883379/), 140 mg clearly worsened function. |
| 3 | Lanabecestat | At 20 mg, scores fell **8.84 vs 8.87** points in the [week 104 analysis](https://clinicaltrials.gov/study/NCT02245737?tab=results). The [trials stopped early](https://pubmed.ncbi.nlm.nih.gov/31764959/) for lack of likely benefit. |
| 4 | Galantamine | Scores fell **8.16 vs 10.81** points at two years in the [trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC3937252/). The 2.65-point difference favored galantamine (p = 0.002). |

**Which result merits more work?** Resveratrol’s difference reached our exploratory size screen (at least 0.20 of a baseline standard deviation). But the study randomized just 119 people. There was weight loss, more loss of brain volume and no clear memory benefit. A [smaller trial with a different regimen](https://pmc.ncbi.nlm.nih.gov/articles/PMC8571425/) was inconclusive. We would look for a repeat with the same formulation, planned measures of daily activity, cognition, weight and serious harms, and follow-up of people who leave early. The evidence does not justify taking a supplement. [Separate neuron and exposure check](SYNAPSE.md)

Galantamine is an [existing treatment](https://www.dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=10497273-d907-0514-e063-6294a90a1362). Its difference here was small (0.12 baseline standard deviations). The trial stopped early and carried earlier observations forward for missing visits. A [24-week comparison](https://clinicaltrials.gov/study/NCT00814801?tab=results) was inconclusive on function. Galantamine used the Disability Assessment for Dementia scale. The other three used the Alzheimer’s Disease Cooperative Study daily living scale. Do not compare raw points across scales or follow-up times.

**Serious events** were recorded in 13/64 vs 10/55 for resveratrol, 123/507 vs 72/501 for the selected semagacestat arm, 117/736 vs 108/738 for lanabecestat and 129/1,024 vs 123/1,021 for galantamine. Semagacestat and resveratrol triggered our two-per-100 review threshold. These are crude counts. Windows and analysis sets differ. We recovered [galantamine death counts from the primary outcome](DAD.md#what-did-we-miss-about-galantamine). Other death totals remain incomplete. A flagged count cannot establish cause. [Safety denominators](everyday/harms.csv) · [Visit, contrast and analysis for each drug](everyday/results.csv) · [Trial populations](everyday/population.csv)

## What did ParticleGAN add?

It moved **galantamine from fifth to fourth**, just inside the four available places. Resveratrol came first using measured, compressed or ParticleGAN tissue. Across all 25 drugs with a known result, ParticleGAN and measured tissue tied on average precision at 0.75. The comparison using measured tissue has one unknown in its first four. That could erase the one-pick gain. Both lists put semagacestat near the top.

![Ranks of all drugs chosen by at least one of five methods. The previous two-position model selected resveratrol but placed galantamine twelfth. Stopping at 1,024 tokens left it sixth. At 8,192 it was fourth with ParticleGAN and fifth with measured tissue.](../../../docs/decoder.svg)

DHA is docosahexaenoic acid. “Signal” means a favorable comparison on the selected daily activity measure. The study’s primary outcome can differ. For example, the [separate 15-drug list](MULTI_PLAN.md) used primary trial outcomes. Both tissue inputs found one signal there, for galantamine. Overlapping drugs and studies give no extra votes.

* With **four choices**, the longer ParticleGAN reading found two signals versus at most one for each of our 50 required comparisons. We used the same prompts, trials and scoring rules across the short and long readings. [Frozen trial choices](EVERYDAY_PLAN.md)
* We needed five known positives, an advantage of at least two under adverse missingness, better precision and a positive lower limit in paired resampling. There were **two positives, 23 misses and 14 unknowns**. Against the [two-position search](SECOND_GENE.md), completing the missing trials could make the gain anywhere from −1 to +1. Against long answers with measured tissue the range was 0 to +1. Resampling whole target groups 5,000 times gave a 95% range of 0 to +3 against either. **We kept the original method decision.**
* The same [ParticleGAN 0.19.0 profiles](LABELS.md) were reproduced on [0.19.1](RELEASE.md). We used 43 distinct drugs shared across the two lists, two blank prompts, three tissue inputs and three random draws per input, for **405 responses**. The [81 saved batches](full_decoder/draws/) include both blanks for each profile and seed. The blank prompts contain no active drug. These draws give no new patient observations.

## Why we would not rely on the order

1. **Output length.** Of the 129 drug answers with ParticleGAN tissue, 106 reached 1,024 tokens and 71 reached 8,192. The median number of distinct recognized genes rose from 471 to 2,419. Reading longer answers moved galantamine from sixth to fourth, but resveratrol was already first. [Length checks](full_decoder/checks/lengths.csv)
2. **Repeats.** Of those 129 answers, 127 included a repeated gene and 93 had a gene on both sides. The published decoder uses the rank, lengths of both lists and the last assigned value at each gene. Counting each gene once per sign changed all four picks and moved resveratrol to eighth and galantamine to seventh. The replacements gave zero signals, three misses and one unknown. Removing genes with conflicting directions gave the same new four choices. [All changes](full_decoder/checks/results.csv)
3. **Blank controls and randomness.** We normally subtract the two blanks’ average and take the median score across draws. Using either blank alone or neither kept resveratrol first and moved galantamine to 8th, 11th or 15th. With the original correction, resveratrol ranked 2nd, 2nd and 1st by draw. Galantamine ranked 13th, 4th and 14th. The predicted effect cleared the gap between the two blanks twice for resveratrol and never for galantamine. [Rank stability](full_decoder/stability.csv) · [Control comparisons](full_decoder/checks/drugs.csv)

## Verify the results



[Plan](FULL_DECODER_PLAN.md) · [Frozen choices](https://github.com/difflabai/alz-perturb-gan/commit/f4996ab5577ad485c10b14a4783aebebe8a76575) · [Extra checks](FULL_DECODER_CHECKS.md) · [Answers by drug](full_decoder/picks.csv) · [All methods](full_decoder/summary.csv) · [Comparisons](full_decoder/paired.csv) · [Decision](full_decoder/decision.json)

From this directory in the [project environment](README.md), use the [pinned Google model](https://huggingface.co/google/cellgemma-e4b/blob/6212145e0131d3744171739ea5232afc6aaa7c76/README.md) as `GEMMA`. We used the Tahoe decoder on constructed tissue profiles. These scores predict gene changes and have no calibrated clinical units. The drug prompt used 1 µM. Trial exposures are separate. The [saved token IDs](full_decoder/draws/) let you replay the work on CPU. The last three commands also compare the files with the original model and decode the saved responses again.

```sh
export PYTHONPATH=..:../trial_effects
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B full_decode.py --check
python -B full_rank.py --check
python -B full_eval.py --check
python -B full_sensitivity.py --check
python -B full_checks.py --check
python -B -m unittest test_full_decode test_full_checks
python -B full_infer.py "$GEMMA" --batch 5 --check
python -B full_decode.py "$GEMMA" --check
python -B full_sensitivity.py "$GEMMA" --check
```

For fresh sampling use a separate checkout, start with an empty `full_decoder/draws` directory and run `python -B full_infer.py "$GEMMA" --batch 5` on the recorded GPU setup. This command can resume existing batches. It writes a new inference record. Replays verify file hashes for the saved archive. A separate sample need not reproduce the same output bytes.
