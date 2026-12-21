# Did the picks preserve everyday skills?

**No new treatment. The two lists found the same small result with galantamine.** Here we asked whether people kept everyday abilities. A memory score or change on a scan couldn’t substitute for that.

**No drug passed twice.** Of 17 drugs with a second trial, 15 missed at least one test and two are still unclear. [Compare the 17 pairs](RECOVERY.md)

**Resveratrol rose from 28th to 3rd of 39.** Reading a second gene brought it into the top four with or without ParticleGAN. It fell to 13th when we subtracted the response in reference tissue. [Compare both directions](SECOND_GENE.md)

![Both lists found the same small galantamine result in four choices. Three other ParticleGAN picks didn’t pass.](../../../docs/everyday.svg)

### How much did people retain?

In a [two-year trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC3937252/), people on **galantamine** lost 8.16 points on the Disability Assessment for Dementia scale. Those on placebo lost 10.81. The gap of **2.65 points** favored galantamine (P = 0.002), but both groups lost abilities. This secondary result reached 0.12 of a baseline standard deviation. Our exploratory threshold was 0.20. Early stopping and missing visits matter. Serious events affected 129/1,024 vs 123/1,021. A [24-week comparison](https://clinicaltrials.gov/study/NCT00814801?tab=results) also favored galantamine but included no difference (1.8 points, 95% interval −0.2 to 3.7). This [existing treatment](https://www.dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=10497273-d907-0514-e063-6294a90a1362) is a useful check on the model.

Both lists included [elenbecestat](https://clinicaltrials.gov/study/NCT02956486?tab=results) and [valiltramiprosate](https://clinicaltrials.gov/study/NCT04770220?tab=results). Neither cleared this test. ParticleGAN swapped [levetiracetam](https://clinicaltrials.gov/study/NCT03486938?tab=results), which lacked the precise test, for [memantine](https://clinicaltrials.gov/study/NCT00322153?tab=results), which didn’t pass this comparison. One trial doesn’t decide use in other groups.

### A lead we missed

**Resveratrol** ranked 28th of 39 with ParticleGAN. In a [safety study](https://pmc.ncbi.nlm.nih.gov/articles/PMC4626244/), the daily activity score fell 6.3 vs 9.2 points over 52 weeks. This secondary result (P = 0.03) cleared our size threshold. Restricting the analysis to people with low baseline spinal fluid amyloid gave P = 0.055. The authors reported weight loss and a greater reduction in brain volume. [Serious events](https://clinicaltrials.gov/study/NCT01504854?tab=results) affected 13/64 vs 10/55, enough to flag a possible imbalance. The registry safety table lacks death counts. Neither this difference nor the scan identifies a cause.

A [separate small study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8571425/) used a different regimen of trans-resveratrol and reported P = 0.06 at 52 weeks. It falls below our enrollment cutoff. **The next useful evidence** would be independent, adequately sized results for the same formulation, with a planned daily activity measure, weight, harms and outcomes for people who leave early. We have no reason here to recommend a supplement.

**Donanemab** falls outside the small-molecule model. A [76-week trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC10352931/) found a 1.70-point advantage on instrumental activities (0.84 to 2.57). A [smaller trial](https://clinicaltrials.gov/study/NCT03367403?tab=results) left room for no difference on that measure. Other outcomes have separate evidence. [Brain swelling and bleeding](https://www.ema.europa.eu/en/medicines/human/EPAR/kisunla) require their own assessment. None of these results shows regained independence.

## Did ParticleGAN improve the choices?

**It didn’t find an extra positive trial.** We kept Google’s [CellGemma](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76) fixed. One list used measured tissue. For the other we used [ParticleGAN 0.19.0 with mixed labels](LABELS.md) to model the tissue. We ranked how far each predicted drug response pointed away from the disease pattern. The fixed prompt level lets us compare predictions. It tells us nothing about a useful or safe dose.

| Rule for choosing 4 drugs from 39 | Possible benefit | Did not clear the test | Couldn’t score |
| --- | ---: | ---: | ---: |
| ParticleGAN with CellGemma | 1 | 3 | 0 |
| Measured tissue with CellGemma | 1 | 2 | 1 |
| Largest trials | 1 | 3 | 0 |

Three of four drugs overlapped. The only unresolved result was on the measured list. **Even if we knew every missing answer**, ParticleGAN could tie or trail by one. We let each shared drug have only one outcome in [these bounds](everyday/paired.csv). The result applies to these fixed lists. More data on different drugs could change which method works best.

* Across the 39 small molecules, 2 passed the stated test and 14 were unresolved. Picking 4 at random would retrieve at least one known positive 20% of the time. We gave no credit for unknowns and kept their count visible.
* Removing trials in either earlier review leaves 19 drugs and zero positives in four picks. None of the four picks had the daily activity score as its primary outcome. See the [secondary outcome checks](everyday/sensitivity.csv).
* A second ranking used protein targets. Of 30 mapped drugs, 30 had a target measured in tissue. This method got **1/4**, with 0 unresolved. The best comparison got 1/4. The pools overlap. Don’t add these counts to the structure comparison.

## How much evidence did we recover?

We searched 469 [protocols](everyday/screen.csv) and kept **78 trials**. The registry supplied 50 aligned statistical tests. Matching reports filled 6 gaps. We could score 56 comparisons. 4 passed and 52 did not. **22 remain unresolved.** We retained 16 unadjusted intervals as checks only. Subtracting two reported group averages cannot supply a missing adjusted test.

To give each drug one chance we took its largest eligible trial, leaving **58** drug records, 4 positive, 35 below the threshold and 19 unresolved. Other trials let us look for repeats. 47 of the 78 trials appeared in earlier reviews. We didn’t train on outcomes, but we know parts of the literature and some studies could be in model training data. This is a retrospective test.

The patient question is whether people with or at risk of Alzheimer’s maintain everyday abilities after at least 24 weeks. Use a total ADCS-ADL, DAD, instrumental, prevention or other trial-defined daily activity scale, including the Functional Activities Questionnaire (FAQ). Verify the scale and direction from the registry before using a value. Higher generally favors independence on ADCS-ADL and DAD. Lower generally favors independence on FAQ. Record disease stage, risk status and background treatment. These [scales](https://pubmed.ncbi.nlm.nih.gov/37325545/) aren’t interchangeable. For a separate larger-effect screen require a difference of at least 0.2 pooled baseline standard deviations on the same scale in the groups compared. If baseline spread is missing leave the screen unresolved. This conventional small difference is an exploratory floor, without assuming individuals would notice it.

A positive means a favorable prespecified comparison with a nominal two-sided P below 0.05 or a 95% interval excluding no effect when a test wasn’t available. The [plan](EVERYDAY_PLAN.md) allowed secondary measures. Multiple tests, selective reporting, missing outcomes, harm or a small effect can all change the interpretation. We didn’t combine scales, impute trial success or count model repeats as people. We found **no new treatment** that met our conditions for follow-up. Don’t use these rankings to change care.

<details>
<summary>Review the records, comparisons and replay steps</summary>

* We saved the [rules](https://github.com/difflabai/alz-perturb-gan/commit/5771653ab8c0a7f37c19b12c402b434d634b6b78), [trial set](https://github.com/difflabai/alz-perturb-gan/commit/1bb8bb347d3cab99ccdeb58be7144c375c5d28bf) and [ranks](https://github.com/difflabai/alz-perturb-gan/commit/ba5a0ccd51e031ff0694cab64cfba63e3137b558) before extracting this outcome set. Each [trial](everyday/protocols.csv) has a [review](everyday_review.csv), [group description](everyday/population.csv), [result selection](everyday_choices.csv), [test and source](everyday/results.csv) and [serious events](everyday/harms.csv). Review numbers start at one within protocol or results separately. Zero means unmatched. Read the notes before using pooled or incomplete safety data.
* [All ranks](everyday/ranks.csv) · [Scores](everyday/scores.csv) · [Methods](everyday/methods.csv) · [Shared targets](everyday/dependence.csv) · [Molecule choices](../../rounds/2026-12-20-everyday-structure/picks.json) · [Target choices](../../rounds/2026-12-20-everyday-target/picks.json). CellGemma made 520 [drug and blank predictions](everyday/forecast.json), including tissue and blood.
* [Every comparison](everyday/comparison.csv) · [Paired estimates](everyday/paired.csv) · [Decision](everyday/decision.csv). We kept lists fixed in 5,000 resamples of related drugs, linking shared targets including complexes. An interval describes variability in credited hits against the best comparator in each resample. Repeated families can contribute more than one copy of a pick. This is separate from refitting a model or reranking slots. [Ties and omissions](everyday_compare.py) are reported even when they hurt the result.
* Use the [model environment](README.md) with the [COPD repository](https://github.com/difflabai/copd-perturb-gan) as `LUNG`, the [Open Targets](../human_targets/README.md) 26.09 directory as `TARGETS` and the pinned CellGemma snapshot as `GEMMA`. Set `PROTOCOLS` to the parent of the `alz` directory of [15 December protocol records](everyday/source.json) and `CACHE` to the directory containing the results cache and registry version. The [18 December snapshot](everyday/reports.csv) includes hashes. The [downloader](everyday_collect.py) accepts `--download` for a separate working cache. Live changes require a new version. Run from this folder. To regenerate the predictions use `--check` instead of `--inspect` with matching hardware and model files.

```sh
export PYTHONPATH=..:../trial_effects
python -Bu everyday_screen.py "$PROTOCOLS" --check
python -Bu everyday_infer.py "$GEMMA" --inspect
python -Bu everyday_rank.py --check
python -Bu everyday_population.py "$PROTOCOLS" "$CACHE" --check
python -Bu everyday_read.py "$CACHE" --check
python -Bu everyday_compare.py --links --check
python -Bu -m unittest test_everyday_rank test_everyday_results test_everyday_report
python -Bu everyday_sensitivity.py "$CACHE" --check
python3 everyday_chart.py --check
```

</details>
