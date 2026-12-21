# Can one network learn the difference between the two neuron groups?

**We fixed a training problem. The average of the measured samples still predicted new people better.** The change in gene activity repeated within the original study. The new model offers no reason to change which drugs we test.

We used cortical excitatory neurons from 540 people in [PsychAD](PROTOCOL.md). We held out 98 people with Alzheimer’s and 82 controls on each of three splits. Every person was held out once. For the [separate Seattle test](SEATTLE.md), the two studies needed a shared set of genes.

## What we changed

The previous shared model learned almost none of a known difference. The [ParticleGAN 0.19.0 guide](https://github.com/HyperGAN/ParticleGAN/blob/v0.19.0/docs/api.md#gantrainer) points users who need group labels to the [component example](https://github.com/HyperGAN/ParticleGAN/blob/v0.19.0/examples/pytorch_loop.py). We used those components in [our training loop](label_fit.py). We kept the ALZ network, training budget and both random seeds.

The same starting point in the model can be drawn for **both groups** in one batch. That happened to 10 of 36 and 11 of 41 distinct points in the first mixed batches. We now carry the group on each draw through generation, scoring and the penalty. We also changed how the two networks share a draw and how the starting points are updated. The comparison with the earlier trainer measures those changes together.

## Can it recover a difference we put in?

We asked it to recover a difference of **2** and then **0**. Both runs had to pass both tests. The earlier [default v21 shared model](UPGRADE.md) recovered only 0.27 and 0.20 on the first test.

| New training loop | Target 2, run 1 | Target 2, run 2 | Target 0, run 1 | Target 0, run 2 |
| --- | ---: | ---: | ---: | ---: |
| New v17, alternating | 2.030 | 1.994 | 0.075 | 0.045 |
| New v17, mixed | 1.984 | 1.915 | 0.052 | 0.028 |
| New v21, alternating | 2.160 | 2.107 | 0.105 | 0.108 |
| New v21, mixed | 1.992 | 1.977 | 0.060 | 0.022 |

All four combinations passed. Within the new loop, alternating groups also worked. Mixing both groups on each update improved the error in the known difference in both v21 runs. Only one v17 run improved. [Every control](labels/controls.csv) · [Change by recipe](labels/change.csv)

## Did it learn the real training data?

The size column is the model’s estimate of the group difference divided by the measured size. A perfect match gives 100%. Direction measures how well two changes line up. A value of 1 means the same direction, 0 means perpendicular and −1 means opposite.

| Model | Size learned | Direction vs training | Agreement between runs |
| --- | ---: | ---: | ---: |
| Original v17, alternating | 2.9% | 0.319 | −0.102 |
| Separate v17 models | 109.1% | 0.974 | 0.964 |
| Separate v21 models | 106.9% | 0.983 | 0.979 |
| New v17, alternating | 94.6% | 0.957 | 0.932 |
| New v17, mixed | 99.9% | 0.991 | 0.986 |
| New v21, alternating | 88.8% | 0.944 | 0.964 |
| New v21, mixed | 99.0% | 0.992 | 0.986 |

## What happened with new people?

The default recipe with mixed groups reduced error in the group difference from **1.02** for the original shared v17 model to **0.38**. The direct average gave **0.35** and also had the lowest error across individual donors. A large age imbalance could make some differences easy to predict in this cohort. These findings cannot show that a drug preserves memory or everyday independence.

Smaller errors are better. The first error measures distance from the observed difference between group averages. The second uses the energy score to judge how well the whole predicted distribution matches the observations. Both give each group equal weight and each person equal weight within a group. A prediction of no difference has no direction. Compare errors within the same table.

**People left out of training**

| Prediction | Group error ↓ | Distribution error ↓ | Direction ↑ |
| --- | ---: | ---: | ---: |
| Measured group averages | 0.345 | 1.869 | 0.944 |
| Same prediction for both groups | 1.030 | 1.897 | — |
| Original v17, alternating | 1.021 | 1.924 | 0.289 |
| Separate v17 models | 0.443 | 1.937 | 0.918 |
| Separate v21 models | 0.406 | 1.913 | 0.928 |
| New v17, alternating | 0.434 | 1.889 | 0.908 |
| New v17, mixed | 0.378 | 1.907 | 0.933 |
| New v21, alternating | 0.487 | 1.887 | 0.880 |
| New v21, mixed | 0.384 | 1.908 | 0.930 |

We [set the decision rule](https://github.com/difflabai/alz-perturb-gan/blob/b9755cc05992ae5f98688d417e92769a2b8113e4/research/treatment/current_v17/LABEL_PLAN.md), [checked the controls](https://github.com/difflabai/alz-perturb-gan/tree/4f8ad82a46a45f47ff52fb55e290c1f4259d6765/research/treatment/current_v17/labels) and [saved all 24 fits](https://github.com/difflabai/alz-perturb-gan/tree/0dfd02df47d5315d49eea1c32514bc8c0897ec67/research/treatment/current_v17/labels) before scoring the new predictions. The earlier results were already known. Each new method had to improve both errors against all five alternatives on average and on at least two of three held-out splits. We also required lower mean errors in the second study where available. None passed. We used the 3,000-update result throughout. The seeds and splits are repeated checks on the same people.

[Training fit](labels/agreement.csv) · [Every score](labels/scores.csv) · [Earlier checkpoints](labels/learning.csv) · [All decisions](labels/tests.csv) · [Treatment report](../README.md)

[What changed with the release defaults?](DEFAULTS.md)

## Reproduce the check

Use Python 3.11 and the [pinned environment](../requirements-0.19.0.txt) in this directory. The first two commands need only the published files. For refitting use the [release instructions](RELEASE.md) to set `CACHE` and `DATA` and prepare the same private donor splits. Choose a fresh folder outside the repository for `CONTROL`.

```sh
python -B label_lock.py --lock --check
python -B -m unittest test_labels test_upgrade
for arm in v17-alternating v17-mixed v21-alternating v21-mixed
do
  for seed in 22 251
  do
    python -B label_control.py "$CONTROL" --arm "$arm" --seed "$seed"
  done
done
python -B label_control.py "$CONTROL" --collect --check
for arm in v17-alternating v17-mixed v21-alternating v21-mixed
do
  for seed in 22 251
  do
    python -B label_lock.py --cache "$CACHE" --arm "$arm" --seed "$seed" --check
  done
done
python -B label_score.py "$CACHE" "$DATA" --check
```
