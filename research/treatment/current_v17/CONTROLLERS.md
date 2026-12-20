# Can we tell which changes in tau need a second look?

**ParticleGAN went from four warnings to seven in 20 checks. Cell counts found eleven.** The best starting rule found eight. We’d keep measuring how many neurons survive before treating lower tau as good news.

![In 20 checks, the first ParticleGAN search caught 4 warnings, the full reading with retention 7, the best starting rule 8 and cell count 11.](../../../docs/controller-check.svg)

Check the free concentration in brain tissue and measure survival, neurites and activity in cells from other people. A drop in ATP can change how we read tau. Neither test measures memory or daily independence.

## What changed?

We tried two changes to [the first search](WARNINGS.md). We taught it how far the reading fell instead of giving it only a warning label. We also let the best starting rule stay when none of the new proposals did better on the training data. Each change got its own check.

The 1,516 compounds came from 618 chemical families. We set aside whole families in four groups. Each rule chose five compounds per group. A warning meant a low reading in the lab. The lower of two five-day ATP scores in one neuron line was below −1 at 5 µM. Two assay readings do not give us two donors. Across the full set there were **172 warnings**. A random selection of 20 would average 2.3.

| How we chose | Found in 20 | Correct order | 95% interval |
|---|---:|---:|---:|
| Warning only, replace the starter | 4 | 58.8% | 53.3% to 64.2% |
| Warning only, keep a better starter | 6 | 62.0% | 55.3% to 68.1% |
| Full reading, replace the starter | 3 | 59.2% | 53.1% to 65.3% |
| **Full reading, keep a better starter** | 7 | 60.6% | 54.6% to 66.3% |
| Same rule, seed 22 | 7 | 60.1% | 54.2% to 65.8% |
| Same rule, seed 251 | 7 | 60.9% | 54.8% to 66.7% |
| Best starting rule | 8 | 58.0% | 51.8% to 64.1% |
| Average of the best 24 starters | 3 | 52.4% | 47.4% to 57.4% |
| Average of generated proposals | 3 | 52.7% | 47.6% to 58.0% |
| Small random changes | 7 | 52.8% | 47.0% to 58.7% |
| New random rules | 7 | 58.2% | 52.6% to 63.7% |
| Regression on full readings | 5 | 61.4% | 55.8% to 67.0% |
| Regression on warnings | 4 | 57.0% | 50.9% to 63.1% |
| Cell count | 11 | 54.1% | 49.5% to 58.6% |

Correct order means a drug with a warning ranked ahead of a drug without one. Chance is 50%. Ties get half credit. The 46,877 comparisons share compounds. We compared different families in the same held group, then resampled whole families 10,000 times, keeping predictions fixed. Giving each family equal weight gave 59.8% for the new search. Removing the largest family gave 61.1%. The control uses a cell count in a different cell type (A549) at 3.33 µM.

## Did either change help?

| Change | Extra warnings | Change in order, percentage points (95% interval) |
|---|---:|---:|
| Keep the starter, warning only | +2 | +3.2 (−1.0 to +7.6) |
| Keep the starter, full reading | +4 | +1.4 (−2.2 to +4.7) |
| Use the reading, replace the starter | -1 | +0.5 (−5.0 to +5.8) |
| Use the reading, keep the starter | +1 | −1.4 (−7.1 to +4.6) |
| Both changes together | +3 | +1.8 (−4.2 to +7.7) |
| New search vs. starting rule | -1 | +2.5 (−1.4 to +7.1) |
| New search vs. cell count | -4 | +6.5 (+0.2 to +12.9) |

Both changes together left 2 of the original 20 choices in place. The new ranking met the minimum for this lab exercise. Neither change met our [rule for a convincing advantage](CONTROLLER_PLAN.md) over the other ways to choose. A fixed result on a small list can change even when the overall order barely moves.

| Training families used | Original order | New order | New rule, found in 20 | Training pairs before → after |
|---|---:|---:|---:|---:|
| 25.0% | 53.1% | 51.5% | 5 | 8,658 → 33,774 |
| 50.0% | 54.4% | 59.6% | 7 | 31,860 → 134,115 |
| 100.0% | 58.8% | 60.6% | 7 | 140,631 → 660,903 |

The pair counts are sums over the four training groups, with repeated use of training compounds. The number of independent observations did not grow.

## Does ParticleGAN produce useful alternatives?

We ran ParticleGAN 0.19.0 Unified v21 on the same [16 inputs](WARNING_PLAN.md), including measured RNA, images and the existing [CellGemma responses](CONTEXT.md). We started with 64 rules and used the best 24 as examples. Each seed generated 24 proposals after 1,200 updates. We gave random search and small random changes the same number of attempts. The combined rule averages the two selected sets of weights.

On full readings the 24 proposals made an average of 22.1 distinct five-drug lists. In 3 of eight fits a proposal beat the best starting rule in training, compared with 3 using the original warning. These are choices made on training data.

| Full readings | Training starter | Training proposal | Proposal on held drugs¹ | Hindsight ceiling¹ |
|---|---:|---:|---:|---:|
| ParticleGAN | 54.2% | 54.0% | 58.6% | 63.9% |
| Random search | 54.2% | 53.9% | 54.8% | 63.5% |
| Local search | 54.2% | 53.4% | 51.7% | 62.6% |

¹ The last two columns score the selected proposal and the best available proposal if we could see the answer in advance. They average the two seeds separately after weighting groups by their test pairs. We never used those hindsight results to pick drugs. The earlier table scores the combined rule. The training columns average eight fits equally and refer to continuous ordering. The test columns use the warning labels.

## Sanity check with a known answer

We made a score from its 16 inputs using alternating positive and negative weights. The generated rules got 84.9% of the artificial pairs right. The starting rule got 85.1%. The search kept its starting rule in 6 of eight fits. We therefore report both the proposals alone and the rule that can keep the starter.

| Artificial score | Correct order |
|---|---:|
| Starting rule | 85.1% |
| ParticleGAN 22 | 81.6% |
| ParticleGAN 251 | 82.7% |
| ParticleGAN | 84.9% |
| ParticleGAN with retention 22 | 85.3% |
| ParticleGAN with retention 251 | 85.5% |
| Regression | 99.0% |

This checks whether a simple signal can be recovered **after** features have been made. The test cannot say whether the measurements contain enough information about real growth or cell function. Regression has an advantage on a constructed linear score.

## Check the work

20 December 2026 · Retrospective. We knew the earlier screen. We froze [the rules](https://github.com/difflabai/alz-perturb-gan/blob/ba15d6d2a28cd51304024a17db023e7ece765708/research/treatment/current_v17/CONTROLLER_PLAN.md) and [the predictions](https://github.com/difflabai/alz-perturb-gan/tree/43ffc9ed41f3a6817cdab5a4fe57fd1fd6f85149/research/treatment/current_v17/controllers) before evaluating this comparison.

[Choices and observed warnings](controllers/results.csv.gz) · [Scores](controllers/summary.csv) · [Paired comparisons](controllers/paired.csv) · [All training runs](controllers/training.csv) · [Proposal checks](controllers/limits.csv) · [Artificial task](controllers/known.csv) · [Decision](controllers/decision.json)

Use the [warning study environment](WARNINGS.md) here. The first command reuses the archived proposals. Add `--refit` to train all 72 fits again, including the 24 from the original study.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B controller_fit.py --check
python -B controller_eval.py --check
python -B controller_chart.py --check
python -B -m unittest test_controller
```
