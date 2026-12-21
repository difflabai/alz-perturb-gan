# Did a model help us find those results?

**Searching every arm and outcome table helped the most.** We recovered [two donepezil comparisons and a larger patch result](DAD.md) from trials that our original search had already visited. We then asked two different questions. Could the models find the most promising drug before the study? Once we know how thinking changed, could they forecast the difference in daily skills?

## Which drug would we have picked before a trial?

We used the previously saved [two-position CellGemma predictions](SECOND_GENE.md) and the [extra drug set](COMPARATORS.md) for donepezil. Each compound had one name, structure and concentration of 1 µM. This amount is a common model input. It does not establish a brain exposure. Each prediction subtracts its own blank. We verified that both sets have the same model, blank vectors, tissue, genes and sign convention. We did not rerank the [39-drug long-answer comparison](FULL_DECODER.md).

| One place on each list | First among six | First among the three existing memory medicines |
|---|---|---|
| ParticleGAN and CellGemma | Rosiglitazone | Galantamine |
| Measured tissue and CellGemma | Galantamine | Galantamine |
| Compressed tissue and CellGemma | Rosiglitazone | Galantamine |
| Names in alphabetical order | Donepezil | Donepezil |

Neither donepezil trial ruled out no difference on its own. Galantamine had one clear result in two trials. None of the three selected rosiglitazone contrasts ruled out no difference. Donepezil had the largest average contrast (+3.50) in the selected data. It ranked third on the generated tissue list. Alphabetical order got there by chance. We use a simple mean here to describe the arms. The separate combined estimate in the [clinical comparison](DAD.md) weights by precision. Bapineuzumab and ponezumab lack suitable molecule strings and are absent only from the molecule screen. [Scores and order](dad/ranking.csv)

## What does a thinking score tell us?

We used 41 trials of 32 other drugs to learn how differences on thinking tests relate to daily activity scores. Those trials used ADCS daily activity questionnaires. We tested how well the relationship carried over to the DAD questionnaire. Each difference is expressed per 100 possible points. A positive value favors treatment. We did not mix questionnaires to estimate a treatment effect.

| Forecast for daily skills | Average error in DAD points | Right direction out of 11 |
|---|---:|---:|
| Always predict no difference | 1.94 | 11 ties |
| Line through zero | 1.60 | 10 |
| Similar measured studies | **1.38** | 10 |
| ParticleGAN v17, primary run | 1.47 | 10 |
| ParticleGAN v17 without added variation | 1.43 | 10 |
| ParticleGAN v21 with added variation | 1.42 | 10 |
| Pair thinking scores with unrelated daily results during training | 1.90 | 10 |
| Copy the rescaled thinking score, added after inspection | 0.84 | 10 |

**All ten correct directions could be read straight off the thinking scores.** Even breaking the link in training kept every direction. Our primary model underestimated the difference in most trials. Its error was 0.09 points larger than that of similar studies (paired drug resampling interval +0.06 to +0.13). Both model seeds missed by about 1.47. Excluding the MMSE trial gave 1.41 versus 1.32. Restricting to 24 weeks gave 0.92 versus 0.84 for only four drugs. Copying the rescaled score was a later check and gets no credit for independent confirmation. The software produced a forecast for each distinct arm. [All errors](dad/errors.csv) · [Direction check](dad/directions.csv) · [Omit one treatment](dad/without.csv)

**Where the model did slightly better.** We subtracted the original arm from each alternative in the same study. For 12 such differences in eight studies, ParticleGAN missed by 1.70 points versus 1.78 using similar studies. Both got ten directions right and tied on two. Breaking the training pairs again gave the same directions. Those comparisons reuse people and include different strengths. They cannot establish a winner. [Paired arms](dad/cross_checks.csv) · [Checks by comparison](dad/cross_summary.csv)

## Can the known results be counted twice?

No. We searched the original 78 records for DAD and disability assessment in **all** outcome titles. We found 12 studies. The ladostigil record did not report the required total thinking score. We kept 11 studies of seven drugs and 12 within-study alternatives, including the two donepezil comparisons. The forecasting test has one primary arm per study. We checked 23 contrasts in total. The molecule question adds donepezil for a total of eight drugs before the two exclusions.

* Keep the previous placebo comparison where available. Use the lower rosiglitazone strength for the unresolved study. Check full-population rows in place of genotype subsets. Use reported adjusted comparisons for paired visits and differences in arm changes otherwise. For SAM-531 the arm values are final scores. We use the adjusted change versus placebo before switching. For valiltramiprosate we found another outcome in the same trial, with a nominal P of 0.276. Ponezumab uses a 90% interval. [Index](dad_review.csv) · [Arms and sources](dad/pairs.csv)
* The models use the [released 0.19.1 wheel](RELEASE.md) with the primary ALZ `unified_v17` training setup. Draw from the same 41 training studies of other treatments at each fit, weighting drugs equally. Reverse both coordinates to impose symmetry. Add independent noise of 0.1 training standard deviations on both coordinates in the main model. Estimate the daily result using nearby generated pairs. Apply the same neighborhood rule to measured pairs. Check both directions of each contrast. Compute mean absolute error within drug and then across drugs. Use 10,000 paired resamples of seven drugs for the primary error comparison. Seeds, arms and virtual observations add no participants.
* The clinical comparisons use the logged population for each outcome. The event tables use crude differences per 100 with Wilson-based Newcombe intervals. The DAD intervals we calculated use Welch standard errors and the reported change scores. The donepezil check derives approximate standard errors from two-sided 95% interval widths and adds the assumed between-study variance before weighting. These selected analyses are descriptive and have no adjustment for trying multiple comparisons.
* The answers were public and we saw them during study selection. The [plan](https://github.com/difflabai/alz-perturb-gan/commit/e8e1c538008315a466c4a644612cfe8cce0f8c60), [question list](https://github.com/difflabai/alz-perturb-gan/commit/484b1c4baadbbdf4a88a2541ff83a4d11b1535ee), [molecule scores](https://github.com/difflabai/alz-perturb-gan/commit/fd86b625e1eaef1346cedf12fcd102d5bb528350) and [forecasts](https://github.com/difflabai/alz-perturb-gan/commit/e13312943e60582121e1f5650b074117f7d3e5c0) show the order of work. This was a retrospective check on different drugs from training. It cannot validate a new treatment rule.

## Reproduce the comparison

Run from this folder using the [release environment](RELEASE.md). For a source refresh, point `DATA` at the same cache as [the daily study extraction](EVERYDAY.md). We check [each trial file hash](everyday/reports.csv) in `outcomes/TRIAL.json`. The first command replays the stored analysis without downloads. The last four commands rerun the extraction and eight fits with the verified wheel at `W`. Regeneration on a different CPU or library version may change the last digits.

```bash
set -e
python -B -m unittest test_dad
python -B dad_data.py "$DATA" --check
python -B dad_clinical.py "$DATA" --check
cache=$(mktemp -d)
python -B dad_fit.py "$cache" --wheel "$W" --index 0 1 2 3 4 5 6 7
python -B dad_fit.py "$cache" --check
```
