# The first forecast failed on a whole family of drugs

[What happened to people](TARGET_FORECAST.md) · [Study design](TARGET_FORECAST_PLAN.md) · [All drug errors](target_forecast/per_drug.csv) · [New comparisons](target_forecast/added.csv)

**More training made the first model less accurate.** When we excluded comparisons with small or mismatched groups and fitted it again, the average of two runs came slightly closer than similar trials. Neither individual run did. We need independent evidence before relying on that difference.

## Which comparisons did we gain?

| Available input | Trials | Drugs |
| --- | ---: | ---: |
| Structure for CellGemma | 26 | 20 |
| Gene target in the tissue profile | 31 | 22 |
| Both inputs | 17 | 11 |
| Either input | 40 | 31 |
| All [paired results](linked/pairs.csv) | 41 | 32 |

The Alzheimer’s tissue profiles let us use targets for 22 drugs. Five drugs shared the APP feature and five the MAPT feature. The gene records cannot distinguish different binding sites or delivery to the brain. Nine more drugs were covered only by the structure test. We had neither input for sodium oligomannate.

The [drug list](target_forecast/drugs.csv) distinguishes recorded, added and missing targets. Across the three projects either method could reach **99 of 102** comparisons, up from 78 using structures. We never combined clinical outcomes across diseases. We still needed a measured result from the same trial to make each forecast.

## Did the new information help?

We knew each treatment difference on a thinking test. We predicted the difference on a daily activities scale. We expressed each as points per 100 of its own range, with better function positive. This rescaling cannot make the instruments interchangeable. The figure multiplies the two donanemab estimates by 59/100 to show the original daily activity points.

We measured the absolute miss for each trial, averaged within each drug, then averaged over drugs. **Smaller is better.** Each row uses the same 31 target-covered comparisons, 22 medicines and 9 drug families.

| Final estimate | Mean error |
| --- | ---: |
| ParticleGAN with the target feature | 2.5545 |
| ParticleGAN with thinking alone | 1.9283 |
| ParticleGAN with the measured tissue feature | 3.3298 |
| ParticleGAN with compressed tissue | 2.3751 |
| ParticleGAN after shifting training features between drugs | 2.5298 |
| Actual trial data with the ParticleGAN tissue feature | 1.7494 |
| Straight line from thinking alone | 1.9145 |
| Average of trials with similar thinking results | 1.7897 |
| Predict no difference | 1.8385 |
| Predict the same fraction of the scale as thinking | 1.8955 |

On the **14 newly covered comparisons** the target model scored 3.2379, a straight clinical line 2.2137 and nearby studies 2.1088. On the **17 shared comparisons** its error was 1.8711 against 1.5022 for the CellGemma feature and 1.3795 for the same structure subset with the clinical input alone. Restricting the target evaluation to drugs without manual extensions gave 2.6251. [All controls and subsets](target_forecast/errors.csv)

**Decision.** The original model failed the [advancement checks](target_forecast/conditional.csv). It needed a 10% reduction in error against every primary control, an advantage for both starts, after every family omission, on new drugs and without manual extensions. It also had to finish the fits. The two individual errors were 2.5062 and 3.1526. [By start](target_forecast/by_seed.csv) · [Omit one family from scoring](target_forecast/omissions.csv)

The two donanemab trials were withheld together with all of the amyloid group. Their forecasts moved from −0.62 and −0.87 on the original scale to +0.27 and +0.37 when we changed the final calculation. Using only observed training trials with the same target feature gave +0.23 and +0.32. The direction alone cannot demonstrate a contribution from simulated trials.

## How the networks connect

1. [ParticleGAN 0.19.1](RELEASE.md) with the [Unified v17 settings](FORMULATION_CHECK.md) estimated RNA differences between tissue groups. We took the mean absolute difference at each drug’s available target genes. This single feature cannot tell us drug action, exposure or toxicity. Shared genes can give different drugs the same feature.
2. For each [held family](target_forecast/queries.csv), we trained another ParticleGAN on the remaining clinical pairs. We supplied the known treatment difference, that difference times the centered target feature, and the outcome. We kept shared targets and related drugs together, fitted all scales on training drugs, weighted drugs equally and reversed the signs of all three quantities together. Missing targets receive the clinical estimate and earn no target coverage.
3. We fitted a line through zero to 4,096 generated examples per checkpoint, with a unit penalty on the standardized target coefficient. The **first forecast** averages two final predictions (seeds 22 and 251). [Error across training](target_forecast/learning.csv) at 0, 750, 1,500 and 3,000 steps was 1.8432, 2.1161, 2.2755, 2.5545. Using half the training drugs gave 1.7542. We kept step 3,000 throughout.
4. Separately, [CellGemma](MOLECULE_FORECAST.md) supplied a structure-based feature from v17 tissue profiles. We fitted the same kind of line to observed trials with structures. Models use overlapping data. A second prediction provides no additional patients.

We completed 56 fits in the [original comparison](target_forecast/runs.csv) and 24 in the [refit](target_forecast/quality/runs.csv), including controls. No fit required a fallback for a constant training feature.

## What if we keep real trials in the last step?

We saw very little variation in at least one generated coordinate in **3 of 8** final target runs (standard deviation less than one tenth of the training value). We tried a [second calculation](TARGET_MIX_PLAN.md) after seeing the first results. The **revised forecast** gives real and simulated training trials half the total weight each. Where both routes exist we average it with the CellGemma estimate. Where only one exists, that route stands alone. The two trials in the chart have only the target route.

| Final calculation for the target route, combined with CellGemma where available | Mean error over 31 drugs |
| --- | ---: |
| Simulated trials | 2.1717 |
| Half observed and half simulated | 1.7071 |
| Observed trials only | 1.7140 |
| Half and half with inputs limited to the training range | 1.7445 |
| Observed trials with the same limits | 1.7377 |

The mixed estimate changed error by −0.0069 compared with observed trials alone. The middle 95% of 20,000 whole-family resamples ran from −0.0220 to 0.0104. These are descriptive checks with few families. They do not account for refitting or trying multiple methods. Giving observed trials equal weight corrected large errors but offered little improvement over using the observed trials alone. The structural and target tests overlap on 17 comparisons. Only those 17 can receive two different estimates.

[Spread](target_forecast/mix/spread.csv) · [Full comparison](target_forecast/mix/errors.csv) · [Paired differences](target_forecast/mix/paired.csv) · [What changed under limits](target_forecast/mix/bounds.csv) · [Checks](target_forecast/mix/conditional.csv)

## What changed after excluding studies and retraining?

The [size rule](LINKED_REVIEW.md) removed five trials, leaving 36, of which 27 had a target. It requires at least 30 per arm in both measurement tables and a smaller to larger denominator ratio of at least 0.8 in each arm. The records need not describe the same individuals.

We held the original family assignments fixed, removed the selected trials from training and testing, and used the original final calculation. This [separate check](TARGET_QUALITY.md) uses the same 27 retained target comparisons for all rows, covering 19 drugs in 7 families.

| Estimate | Mean error |
| --- | ---: |
| Original model, rescored on these drugs | 2.1097 |
| Target model trained again | 1.3170 |
| Straight clinical line trained again | 1.5055 |
| Similar trials | 1.3617 |
| Observed trials with the ParticleGAN feature | 2.8907 |
| Clinical ParticleGAN | 1.6093 |
| ParticleGAN with measured tissue | 1.9374 |

The two-run mean beat nearby trials for 11 of 19 drugs. The 3.3% gain reversed to a loss of 0.091 points if we omitted the amyloid group from scoring. The advantage for the 10 drugs reached only through targets was 1.110 versus 1.245 points across three families. One family omission could also overturn that result. No standalone seed replicated the overall win.

The two individual target runs scored 1.4720 and 1.6180. After retraining, the average prediction changed the error by −0.0446 versus similar trials (family resampling range −0.2663 to 0.2073). Each family omission removes only its scores. We did not change the decision rule or replace the primary result.

[Exclusions and group sizes](target_forecast/quality/eligibility.csv) · [Earlier and refitted estimates](target_forecast/quality/comparisons.csv) · [All errors](target_forecast/quality/errors.csv) · [Starts, omissions and resampling](target_forecast/quality/robustness.csv)

**Next test.** Check prediction of daily skills in another drug family, with comparable disease stage, similar measurement times and explicit handling of missing follow-up. A gain on a thinking test alone does not demonstrate preserved independence.

## Reproduce the comparison

We knew the published trial results. We separated fitting from scoring to catch leakage in the code. The following records document the order of work. They cannot make this an independent clinical validation.

* [Initial plan](https://github.com/difflabai/alz-perturb-gan/blob/1d509666b1002d38fed6dc01d9feccba8e4f9fe7/research/treatment/current_v17/TARGET_FORECAST_PLAN.md) · [Training inputs](https://github.com/difflabai/alz-perturb-gan/blob/9a6d5265a32e903e31dbc61a5fc9b129912d731e/research/treatment/current_v17/target_forecast/inputs.json) · [Predictions saved before scoring](https://github.com/difflabai/alz-perturb-gan/blob/2f67624c4f1b92fef891216a7e5b99637aba4ff2/research/treatment/current_v17/target_forecast/predictions.json) · [Original score](https://github.com/difflabai/alz-perturb-gan/blob/b8d6466a31a7fd073183d5b1eb6751c9e452958c/research/treatment/current_v17/target_forecast/evaluation.json)
* [Mixing plan after the first results](https://github.com/difflabai/alz-perturb-gan/blob/8c53e212998aa1a91d48e8051973369eda976d15/research/treatment/current_v17/TARGET_MIX_PLAN.md) · [Refit rules](https://github.com/difflabai/alz-perturb-gan/blob/693641b17b9da49bb13803f9f78033c210aaf7aa/research/treatment/current_v17/TARGET_QUALITY.md) · [Refit predictions before scoring](https://github.com/difflabai/alz-perturb-gan/blob/d480f98c2ad2c319b5933a2ca663f59d51114f58/research/treatment/current_v17/target_forecast/quality/forecasts.json)

Use Python 3.11 with the [project packages](../requirements.txt). Run in this directory from a checkout of the repository. The [release check](active_release.py) verifies the wheel digest and the 280 installed Python files. Replay uses the saved weights and tissue features. It needs no patient records or new CellGemma inference.

```bash
export PYTHONPATH=..:../trial_effects PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
tmpdir=$(mktemp -d)
python -m pip download --no-deps --only-binary=:all: -d "$tmpdir" particlegan==0.19.1
wheel="$tmpdir/particlegan-0.19.1-py3-none-any.whl"
python -B target_data.py --check
python -B target_predict.py --wheel "$wheel" --root target_forecast/models --check
python -B target_evaluate.py --check
python -B target_mix.py --wheel "$wheel" --root target_forecast/models --check
python -B target_limits.py --check
python -B target_quality.py prepare --check
python -B target_quality.py predict --wheel "$wheel" --root target_forecast/quality/models --check
python -B target_quality.py grade --check
python -B target_robustness.py --check
python -B -m unittest test_target_forecast test_target_mix test_target_quality test_target_robustness
```

To train again in new directories, keep the same environment and wheel. Replay from those directories with the same checks.

```bash
python -B target_fit.py --wheel "$wheel" --root "$tmpdir/first" --part 0 1
python -B target_predict.py --wheel "$wheel" --root "$tmpdir/first" --check
python -B target_mix.py --wheel "$wheel" --root "$tmpdir/first" --check
python -B target_quality.py fit --wheel "$wheel" --root "$tmpdir/refit" --part 0 1
python -B target_quality.py predict --wheel "$wheel" --root "$tmpdir/refit" --check
```

See [the profile check](FORMULATION_CHECK.md) to repeat the tissue and CellGemma inputs.
