# How well did training profiles recover changes in cortical neurons?

**Use the measured group difference as a reference.** Separate ParticleGAN fits recovered 49 of 89 additions to CellGemma’s top 1,000 source genes across held folds. The direct training difference recovered 56. The joint model recovered 0 and reproduced only 2.4% of the length of the measured rank change. Shrinking the direct difference toward zero gave the smallest rank error. None of these measures tests a treatment effect.

The three folds each contain 82 controls and 98 cases. A contrast between postmortem groups cannot establish that any drug would preserve neuronal function. See the [donor split and full RNA results](../current_v17/FULL_RNA.md), the [diagnostic plan](https://github.com/difflabai/copd-perturb-gan/blob/4dc092d/research/treatment/cell_state/RANKS.md) and the [intervention comparison](PROTOCOL.md).

| Estimate | Additions predicted | Also observed | Relative length | Cosine | Rank error | Error after mean shift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No change | 0 | 0 | 0.000 | – | 1.0000 | 1.0000 |
| Training mean difference | 91 | 56 | 0.980 | 0.890 | 0.2356 | 0.2351 |
| Training difference with shrinkage | 82 | 51 | 0.879 | 0.889 | 0.2308 | 0.2324 |
| Mean in eight components | 77 | 48 | 0.904 | 0.866 | 0.2675 | 0.2691 |
| Components with shrinkage | 76 | 48 | 0.856 | 0.865 | 0.2689 | 0.2695 |
| Joint ParticleGAN | 0 | 0 | 0.024 | 0.225 | 0.9878 | 0.9891 |
| Separate ParticleGAN fits | 79 | 49 | 0.946 | 0.864 | 0.2727 | 0.2715 |

An addition is a gene that enters a top-1,000 list in the second group relative to the first in the **same fold**. Counts sum across folds and can repeat a gene. Donors enter only one held fold. The other quantities are averages across folds with equal weights. Length compares the norms of predicted and measured changes. Rank error is mean squared error divided by the error from predicting no change. A value below one means better prediction. The last column uses the second gene list in the prompt after adding the fixed Tahoe average change.

[Fold data](ranks.csv) · [Pooled prompt differences](states.csv) · [Code](https://github.com/difflabai/copd-perturb-gan/blob/4dc092d/research/treatment/cell_state/ranks.py) · [Tests](https://github.com/difflabai/copd-perturb-gan/blob/4dc092d/research/treatment/cell_state/test_ranks.py)

To reproduce, run from the COPD treatment branch’s `research/treatment/cell_state` directory using the same model revision as [the prompt comparison](PROTOCOL.md), the current project's repository root and its [reconstruction data](../current_v17/README.md).

```sh
python -B -m unittest test_ranks
python -B ranks.py "$PROJECT_ROOT" "$DATA_ROOT"
```
