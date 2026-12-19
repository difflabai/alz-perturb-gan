# Did the new model predict neuron differences more accurately?

**It improved on the previous generator, but the averages from real donors did better.** Keep the existing treatment decisions. No new drug qualified for a test on the strength of this model.

We used cortical excitatory neuron samples from 540 people in PsychAD. In each of the three splits we held out 98 people with Alzheimer’s and 82 controls. Each person was held out once. There is no independent cohort in this test.

## First we checked that the model could learn a known answer

We [updated to ParticleGAN 0.19.0](RELEASE.md). With a known difference of 2 between two sets of artificial observations, the new default recipe, Unified v21, recovered **2.06 and 2.01** when we trained a separate model for each group. With identical groups, the estimates fell to 0.10 and 0.13. Alternating groups through a shared model recovered just 0.27 and 0.20 of the intended 2. Only separate fits met the [control requirements](https://github.com/difflabai/alz-perturb-gan/blob/3b8474c37dff762aa2726de255cce67283861e4e/research/treatment/current_v17/UPGRADE_PLAN.md). [All control results](v21_controls.csv)

## Next we checked the fit to the training donors

A value near 100% means the model learned the size of the difference in the training data. Direction agreement is a cosine. A score of 1 means the same direction, 0 means perpendicular and −1 means opposite. Two training runs used different random seeds.

| Model | Size recovered | Agreement with training direction | Agreement between runs |
| --- | ---: | ---: | ---: |
| v17, alternating groups | 2.9% | 0.319 | −0.102 |
| v17, separate models | 109.1% | 0.974 | 0.964 |
| v21, separate models | 106.9% | 0.983 | 0.979 |

## Did the prediction hold up in other people?

**Donors held out of training**

| Source of the prediction | Error in the group difference ↓ | Error across cells ↓ | Direction agreement ↑ |
| --- | ---: | ---: | ---: |
| Training donors by group | 0.345 | 1.869 | 0.944 |
| Same distribution for both groups | 1.030 | 1.897 | — |
| v17, alternating groups | 1.021 | 1.924 | 0.289 |
| v17, separate models | 0.443 | 1.937 | 0.918 |
| v21, separate models | 0.406 | 1.913 | 0.928 |

Both approaches predicted a similar direction in the held-out people. The direct average made fewer errors in the size and direction of that difference and in predicting the whole distribution. A second cohort is still needed. This comparison cannot show whether any medicine preserves memory or everyday independence.

The first error is the distance between predicted and observed differences in the eight fitted coordinates. The second is an energy score for the cell profiles. Smaller errors are better. The pooled baseline predicts zero difference, which has no direction. We gave donors equal weight within each group, weighted the groups equally, averaged the two training runs per split, then averaged the three splits.

We used the same 3,000 updates in each comparison. With separate networks each received 1,500 updates. Both needed the correct group label in the penalty. The shared network and separate networks have different numbers of parameters. We checked the earlier [v17 comparison](SEPARATE.md) against its archived scores. This is a retrospective study. We knew the earlier results, then [saved all six new predictions](https://github.com/difflabai/alz-perturb-gan/tree/d6ed7c8f8cfc2c9d2ed212718ca1d2978743a3e4/research/treatment/current_v17/v21) before calculating their scores. We required lower average error on both measures against each of four alternatives, wins in a majority of splits on each measure and no reversal in an independent study where available. The model fell short. We stopped before a new drug ranking with this reference.

[All splits](v21/scores.csv) · [Training checkpoints](v21/learning.csv) · [Direction by split](v21/agreement.csv) · [Which tests passed](v21/tests.csv) · [Scoring code](score_v21.py)

## Reproduce the result

From this directory, use the [environment and private cache instructions](RELEASE.md). The first two commands need only the published files. For the last two commands, prepare the `current_v17` splits as in the release check. To reproduce the same control scores, use the specified CPU environment.

```sh
python -B fit_v21.py --lock --check
python -B -m unittest test_upgrade
python -B control_v21.py "$CACHE/control" --check
python -B fit_v21.py --cache "$CACHE" --lock --check
python -B score_v21.py "$CACHE" "$DATA" --check
```
