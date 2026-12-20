# Why did more training leave the shortlist nearly unchanged?

**The 768 proposals brought no new compound into contention. Nine of the final 20 still need a clear interference check.** We followed every set of weights the model proposed in our [four-round test](ITERATION.md). The starting rules already had a way to reach 39 compounds with a documented pass. ParticleGAN picked 11 in its final 20.

![The 768 ParticleGAN proposals reached no compounds outside the original 103. Of those 103, 39 passed. Only 11 of the final 20 had clear passes.](../../../docs/choice.svg)

Here a pass required a tau signal with a clear interference test. These are readings from one experiment. A pass cannot establish a memory or daily function benefit. [See the treatment question and supporting trials](EVERYDAY.md).

## What held us back?

1. **The inputs limited who could get picked.** Of 115 compounds known to pass, 44 had at least five competitors in their group with strictly higher values on every one of our 16 inputs. No weighted average with all weights nonnegative could put them in the top five. Including ties decided by the earlier key raised this exclusion count to 46. No two compounds in a group had identical inputs. The remaining compounds are only possibilities. [What we counted](choice/range.csv)
2. **The model proposed different weights that often made the same choice.** The 768 proposals contained 761 distinct weight vectors counted within groups, but produced only 77 different sets of five. Only 24 sets differed from every starting set. The new sets mostly rearranged familiar compounds. [Changes by round](choice/rounds.csv)
3. **Training success did not identify the strongest lists.** If we used the held answers to choose one starting rule in each group, we could get 18 passes. Adding the ParticleGAN proposals kept that number at 18. Restricting that hindsight exercise to rules tied for the most training passes left at most 12. Our actual rule got 11 with 9 unresolved and no definite failures. Only hindsight can tell us which rule would have done best in each group.

Nine unclear controls leave a larger uncertainty than the one-pass difference from the forest. We would seek a measurement that can separate a real tau signal from interference before treating the ranking as a guide to new treatments.

## Which alternatives broadened the search?

Each group had 64 starting rules, then 192 proposals for each method. Each rule named five compounds. A **new compound** never appeared on a starting list for that group. The final column scores only the five picks per group from the winning rules. The other columns use the union across attempts, so their counts can exceed 20.

| Method | Distinct sets of five | New compounds | New with a pass | New unclear | Final passes / 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting rules | 143 | 0 | 0 | 0 | 11 |
| ParticleGAN with feedback | 77 | 0 | 0 | 0 | 11 |
| ParticleGAN, fixed examples | 104 | 3 | 2 | 1 | 11 |
| Random weights | 138 | 4 | 1 | 2 | 11 |
| Local changes | 150 | 1 | 0 | 1 | 12 |
| Fitted Gaussian | 93 | 2 | 1 | 1 | 11 |

## Could a small implementation change explain the result?

* **Ranking the inputs.** Among 15,552 single-channel scores, 29 exceeded the largest training value. Converting raw scores to ranks against the training compounds joined some values into ties. The last available slot spanned a tie in 11 of 64 lists after the conversion and 0 before. 5 lists changed membership, replacing 5 positions. Across 320 positions, including repeat appearances of the same compound, passes changed from 141 to 140. [All 16 inputs by group](choice/transform.csv)
* **Restricting the weights.** Converting raw proposals to nonnegative weights summing to one changed the chosen set in 104 of 768 attempts. This is worth testing separately. A different set need not be better.
* **Averaging.** The two final seeds found 11 and 11 passes in 20. In one of four groups the two winners chose the same five. In all four groups averaging the weights yielded the same five as at least one winner. [Individual seeds, final rule and shuffled labels](choice/graded.csv)
* **Missing results.** With every unresolved pick credited, the result could reach 20 of 20. With none credited, it stays at 11. The extra choices brought no new confirmed passes. We did not count repeated selections or generated weights as new experiments.

<details><summary>Reproduce the audit</summary>

We knew the [earlier findings](ITERATION.md). This diagnosis uses exactly the original held families, proposals from [ParticleGAN 0.19.0](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.19.0), no local repair, and the original full-data training labels. Each group has separate families and a fixed key order. We reconstructed each search, verified every winning prediction and recorded all proposed lists before summarizing them. The controls match proposal budgets. The two ParticleGAN searches share the first round. The four groups are the units used for the hindsight calculations. Only training data determined real choices. This audit cannot give a new estimate of clinical efficacy.

[Plan](CHOICE_PLAN.md) · [Locked lists](https://github.com/difflabai/alz-perturb-gan/tree/950db8835e5f2d1fc1a231b0434848f7e297838d/research/treatment/current_v17/choice) · [Breakdown by group](choice/diagnosis.csv) · [Zero-based compound indices in saved key order](recheck/keys.csv.gz) · [Uncertainty for the actual rule](iteration/tests.csv)

Use [the same environment and three repositories](RECHECK_REPLAY.md) and run from this folder.

```sh
export PYTHONPATH=..:../trial_effects
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0
python -B choice_replay.py --check
python -B choice_eval.py --check
python -B choice_chart.py --check
python -B -m unittest test_choice
```

</details>
