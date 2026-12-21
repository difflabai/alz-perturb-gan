# Can a thinking test tell us who keeps everyday skills?

**We couldn’t predict daily skills reliably.** In **41 trials of 32 drugs**, our main ParticleGAN model was slightly less accurate than simply assuming no difference between groups. Even the largest favorable difference on a thinking test didn’t show a clear gain in everyday function.

**What this changes.** We would not advance nicotinamide on the strength of its [first-place score with the shorter CellGemma output](NOTATION.md). We would require a clearer signal that people can manage daily tasks for longer. This test found no new treatment.

![All three thinking estimates favored treatment. Only donanemab showed a clear difference in daily skills here. ParticleGAN estimated small benefits in all three.](../../../docs/linked.svg)

## What did the model miss?

We compared treatment with placebo in each study. We put each test on a 100-point scale and oriented both so higher is better. The chart and table show differences between groups. They do not tell us how many people improved. The model used the thinking result to predict the daily skills result. These examples were selected after review.

| Drug and follow-up | Thinking | Model forecast for daily skills | Measured daily skills |
| --- | ---: | ---: | ---: |
| [Donanemab, 76 weeks](https://pmc.ncbi.nlm.nih.gov/articles/PMC10352931/) | +1.56 | +0.18 | +2.90 |
| [Nicotinamide, 48 weeks](https://pmc.ncbi.nlm.nih.gov/articles/PMC11655133/) | +2.31 | +0.53 | −5.02 |
| [Semorinemab, 49 weeks](https://pubmed.ncbi.nlm.nih.gov/37643887/) | +4.13 | +0.37 | −1.06 |

* In early symptomatic disease, daily function declined more slowly with donanemab. The trial’s adjusted difference on its original instrumental activity scale was 1.70 points (95% interval 0.84 to 2.57). The model missed most of this difference. Brain swelling or fluid changes on scans occurred in 24.0% versus 2.1%. Some were symptomatic.
* Nicotinamide had only 20 people per group with these [registry measurements](https://clinicaltrials.gov/study/NCT03061474?tab=results). The trial’s adjusted results were inconclusive on both scales. The point estimates favored treatment by 1.93 thinking points (P = .32) and placebo by 3.10 daily activity points (P = .10), in original units. Serious events were reported in 2 of 24 versus 6 of 22 participants. The sample is too small to establish safety or harm.
* With semorinemab in moderate disease, a 2.89-point advantage on the original thinking scale came with a daily activity difference of −0.83 points (95% interval −3.39 to +1.72). The trial had two primary outcomes. Only thinking showed a clear difference. Serious events occurred in 23 of 135 versus 22 of 132 people.

All three chart forecasts use the model trained with a little added variation. The reported differences in the table come from subtracting arm means. Adjusted trial contrasts can differ. Disease stages, follow-up times and test versions vary. A point on one version need not mean the same thing on another.

[Reported group means](linked/pairs.csv) · [Clinical tests](everyday/results.csv) · [Trial populations](everyday/population.csv) · [Harms](everyday/harms.csv)

## Was it just a mismatch between tests?

We kept 41 of 78 studies with usable paired results. We matched the visit, group and treatment, then compared the thinking scale ADAS-Cog with the daily activity scale ADCS-ADL. With only the 22 trials using the two most common scale ranges, our main model still scored 1.50 versus 1.48 for assuming no difference. In the 12 trials with the same 11- and 23-item versions it scored 0.70 versus 0.66.

One very small [aducanumab study](https://clinicaltrials.gov/study/NCT05310071?tab=results) had an unusually large daily difference. We removed it before training and testing. Error fell from 1.82 to 1.64 points, still above 1.59 for assuming no difference. With 36 studies having larger, similarly sized groups, the original forecasts scored 1.50 versus 1.48. Removing small groups alone did not fix the problem.

[Matching decisions](LINKED_REVIEW.md) · [All exclusions](linked/review.csv) · [Refit without the small trial](linked/refitted.csv)

## Did ParticleGAN improve the forecast?

Error is the average miss on the daily skills scale per 100 possible points. Adding a little variation made the two runs agree more often, but their combined answer got **6% worse**. Error exceeded the no-difference forecast by 0.133 points (95% interval −0.049 to +0.343). Breaking the connection between thinking and daily life also gave lower error than the smoothed model. **Keep the daily task measurement.**

| Approach | Average error, lower is better |
| --- | ---: |
| Similar real trials | 1.996 |
| Straight line through zero | 1.859 |
| Straight line with an intercept | 1.905 |
| No difference | 1.808 |
| Average of training drugs | 1.811 |
| ParticleGAN v17, half the training drugs | 1.915 |
| **ParticleGAN v17, original test** | **1.825** |
| ParticleGAN v21, same budget | 1.827 |
| Straight line through v17 generated pairs | 2.045 |
| v17 with the training data choosing when to stop | 1.857 |
| v17 with a different hidden layer activation | 1.826 |
| v17 with direct distances throughout the prototype update | 1.835 |
| v17 with only the first distance fixed | 1.842 |
| v21 with only the first distance fixed | 1.793 |
| **Released v17 with smoothing** | **1.942** |
| Original v17 with the measurements unpaired | 1.858 |
| Smoothed v17 with the measurements unpaired | 1.854 |

### How we tested it

We kept every trial of a drug together and took turns leaving out one of four groups. The model learned two related measurements from the other drugs. Given the first measurement for a drug left out, we averaged the second measurement among similar generated examples. We used the same rule on real training examples. The [original test](LINKED_PLAN.md) gives each drug equal weight and asks for at least 10% less error than the strongest simple method, with both runs ahead, a paired interval excluding zero and worse results after breaking the link. No version established that advantage. Uncertainty comes from 10,000 resamples of fixed drug errors. Training sets overlap and these intervals do not include retraining or the uncertainty within each trial.

* The model learned a [known relationship](linked/synthetic.csv) in a test with artificial data. With the real trials, **7 of eight** original v17 fits retained less than a tenth of the usual variation in at least one measurement at the end. We tested [when to stop](LINKED_REPAIR.md) and [why repeated observations matter](LINKED_DISTANCES.md). Adding noise of one tenth of a training standard deviation on each axis avoided this loss in **all eight** fits. That is a training choice. It adds no new patients.
* We traced a separate rounding problem to the first calculation of distances between examples the model uses as reference points. Exact duplicates can appear slightly different. The [proposed fix](https://github.com/HyperGAN/ParticleGAN/pull/766) at least doubled the starting variance in 2 of eight regular v17 fits. The [one-call comparison](LINKED_INITIAL.md) used a local change to the 0.19.1 release. Other than the explicitly marked distance tests we used the published package. The [paired results](linked/initial_paired.csv) show both versions.
* We already knew the trial reports. The original split preceded fitting. The additional methods came after inspecting problems with the first results. This new test uses clinical trial summaries only. Our separate CellGemma work uses gene predictions. Neither method estimates individual benefit from these data.

[Every original forecast](linked/trials.csv) · [All methods](linked/errors.csv) · [Learning curves](linked/learning.csv) · [Timing](linked/repair_errors.csv) · [Smoothing](linked/dist_errors.csv) · [First distance](linked/initial_errors.csv)

## Reproduce the comparison

[Inputs](https://github.com/difflabai/alz-perturb-gan/commit/3cbad17ffdb32eb01b395c2edabc68f141b801b6) · [First forecasts](https://github.com/difflabai/alz-perturb-gan/commit/15ee17a2aa45e4beb96afe4f7f321a10d0c88727) · [Timing forecasts](https://github.com/difflabai/alz-perturb-gan/commit/a3eb857c7933e129f0d278f9cb8acfb8038f9482) · [Distance and smoothing forecasts](https://github.com/difflabai/alz-perturb-gan/commit/30f331e2c3b2d15cf6d162c396788f06ae1dca34) · [One-call forecasts](https://github.com/difflabai/alz-perturb-gan/commit/d5686c49d3cc56526e1293c4fd65ac7ec3557171)

Use the [active environment](RELEASE.md) with Python 3.11 in this directory. We used the [Alzheimer’s settings](../formulation.active.json), two seeds, 3,000 updates per run and 4,096 generated examples at each saved step. The 112 training runs include controls and exact replays. There are still only **41 trial comparisons for 32 drugs** in the main test. To check from the committed files, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for script in linked_fit linked_exclude linked_eval linked_repair linked_repair_eval linked_distance linked_distance_eval linked_initial linked_initial_eval
do
    python -B "$script.py" --check || exit 1
done
python -B linked_distance.py --check --replay
python -B -m unittest test_linked test_linked_repair test_linked_distance test_linked_initial
```

For the technical control set `W` to the verified 0.19.1 wheel and run `python -B linked_control.py "$W" --check`. With the matching [trial snapshot](EVERYDAY.md) in `DATA`, run `python -B linked_data.py "$DATA" --check`. To reproduce training from the saved pairs, give each script a separate empty cache directory, then verify the outputs. The model draws are deterministic in our recorded environment. Different libraries and hardware may affect the last digits.

```bash
set -e
cache=$(mktemp -d)
for spec in fit:32 exclude:8 repair:32 distance:24 initial:16
do
    part=${spec%:*}
    count=${spec#*:}
    python -B "linked_$part.py" "$cache/$part" --wheel "$W" --index $(seq 0 "$((count - 1))")
    python -B "linked_$part.py" "$cache/$part" --check
done
```
