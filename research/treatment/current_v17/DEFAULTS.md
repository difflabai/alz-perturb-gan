# Does changing ParticleGAN’s settings help predict neurons?

**We found a fix for part of the error. We still get a better prediction from measured samples.** The model produced too little variation. Restoring how the measurements vary together cut the error for new people from **1.9164 to 1.8779**. Choosing 64 measured examples gave **1.8750**. Lower is better. This check does not change which medicines we would study.

The measured difference held up well across the three splits. The model still lost information. The [Seattle analysis](SEATTLE.md) used different shared genes and is outside this comparison.

## What improved and what got worse?

We kept the [same people and training splits](LABELS.md) and ran 24 more fits with [ParticleGAN 0.19.0](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.19.0). We tested the default recipe at the same model size, training budget and number of predictions. It estimated the average difference between the groups a little better. Its description of the full range of samples got worse.

| How we predicted the people held out | Error in the group difference ↓ | Error for the full distribution ↓ |
| --- | ---: | ---: |
| Use the measurements in each group | 0.3454 | 1.8693 |
| Ignore the group labels | 1.0301 | 1.8968 |
| Previous v21 settings with [corrected labels](LABELS.md) | 0.3838 | 1.9077 |
| Only change how distances are weighted | 0.3925 | 1.9169 |
| Only remove added noise | 0.3626 | 1.9071 |
| **Default v21** with both changes | 0.3799 | 1.9164 |
| Also use the example’s starting points | 0.3803 | 1.9176 |

We measured the average distance from the true group difference and the energy score, which rewards both accuracy and realistic variation. Units are specific to this study. No change beat all nine comparison methods on both errors under the [decision rule](DEFAULT_PLAN.md). We used the last of 3,000 updates, regardless of earlier scores. [Learning curves](defaults/learning.csv) · [Each comparison](defaults/tests.csv)

## Is 64 too few?

For each group, give every method room for just 64 predictions. The selection rule adds one measured example at a time to best represent the training data. Random sampling uses the expected score over all draws. We kept each person’s total weight equal within a group. The two model settings use the same capacity.

| Approach | Error for the full distribution ↓ |
| --- | ---: |
| All training measurements, no limit | 1.8693 |
| 64 random measurements | 1.8988 |
| 64 selected measurements | 1.8750 |
| 64 generated points, previous v21 | 1.9077 |
| 64 generated points, default v21 | 1.9164 |
| Adjust their spread only | 1.8864 |
| Adjust their average only | 1.9123 |
| Adjust both | 1.8823 |
| Adjust average and how measurements vary together | 1.8779 |

The default captured **71.5%** of the measured spread on average. We estimated every adjustment from training samples alone. Matching their average forces a tie on the group difference. That cannot qualify as an improvement over the measurements. [8 to 64 examples](defaults/sizes.csv) · [Variation by group](defaults/spread.csv) · [Results for both settings](defaults/changed.csv) · [Which adjustments helped?](defaults/decisions.csv)

## How we checked

This is a retrospective comparison. We knew earlier results. We recorded the [settings plan](https://github.com/difflabai/alz-perturb-gan/commit/9b67f8c763d2de905dbb40651900366f8aab5f92), checked a known difference of 2 (recovered 1.944–2.049) and zero (0.025–0.045), then [saved the models](https://github.com/difflabai/alz-perturb-gan/commit/ef4b148f9e0e88d7b33472e5ca27f1980b89e40f) before scoring. We set the [equal-size rule](https://github.com/difflabai/alz-perturb-gan/commit/100629131ac90d99fa7fabbd1e718307534fa7ec) and later the [variation check](https://github.com/difflabai/alz-perturb-gan/commit/135d5fd6a62bffd510039fe429924f688b8e1bdb) before running each follow-up. We report all of them. Seeds, repeated splits and generated rows add no people. None measures drug response.

[Known differences](defaults/controls.csv) · [After scaling](defaults/spread_controls.csv) · [Model checksums](defaults/lock.json) · [Study design](LABEL_PLAN.md)

<details>
<summary>Reproduce the results</summary>

In this directory, use Python 3.11 and [the pinned environment](../requirements-0.19.0.txt). These commands use only published files.

```bash
python -B -m unittest test_recipe_defaults
python -B recipe_lock.py --check lock
python -B recipe_score.py --check
python -B recipe_budget.py --check
python -B recipe_spread.py --check
```

For a full rerun, prepare `CACHE` and `DATA` using [the release instructions](RELEASE.md). Keep all source material and individual data outside the checkout. Each synthetic fit is shared across projects.

```bash
set -e
CONTROL="$(mktemp -d)"
STATS="$(mktemp -d)"
for seed in 22 251; do
  for test in shift null; do
    for arm in v21-mixed geometry plain default example; do
      python -B recipe_fit.py "$CONTROL" "$arm" "$seed" "$test"
    done
    python -B recipe_spread.py --folder "$STATS" --control "$test" --seed "$seed"
  done
done
python -B recipe_lock.py --check controls "$CONTROL"
python -B recipe_spread.py --check --folder "$STATS"
for arm in geometry plain default example; do
  for fold in fold0 fold1 fold2; do
    for seed in 22 251; do
      python -B recipe_lock.py --check train "$CACHE" "$arm" "$fold" "$seed"
    done
  done
done
python -B recipe_lock.py --check lock
for script in recipe_score recipe_budget recipe_spread; do
  python -B "$script.py" "$CACHE" "$DATA" --check
done
```

The size comparison uses expected **squared** error in the group difference so random draws and paired subsets can be checked exactly. The displayed root mean square in [the file](defaults/sizes.csv) differs from the mean distance in the first table. The energy score uses the same definition throughout. See the [size plan](BUDGET_PLAN.md) and [variation plan](SPREAD_PLAN.md).

</details>
