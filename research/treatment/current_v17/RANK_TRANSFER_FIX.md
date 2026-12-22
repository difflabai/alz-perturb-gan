# A separate test of the duplicate-distance fix

22 December 2026. The [original test](RANK_TRANSFER_PLAN.md) stays on ParticleGAN 0.19.1. During training the Alzheimer’s holdout with both sources and seed 22 stopped at update 9. We reproduced the same error at the same update with the same initial sample, examples, training stream and global torch seed. The exact v17 Burg calculation could no longer factor a matrix in single precision.

Before scoring the new combinations we inspected the first batch in each run. Repeated examples can produce a small positive distance at initialization. In the failed run the median positive spacing was 0.000977. Direct subtraction gave 0.816497. The variance depends on the **square** of the spacing. A short diagnostic run with the change in [ParticleGAN PR 766](https://github.com/HyperGAN/ParticleGAN/pull/766) passed update 30. This checks the calculation, it does not tell us whether the rules improve.

## What changes

Run all 14 fits again in a separate directory. Change only the initial spacing calculation in the v17 module. Verify the original wheel, all 280 Python files and the modified file against [the proposed source](https://github.com/HyperGAN/ParticleGAN/blob/1d27e97dc5128a29496b8845aaaa56909bc866e3/particlegan/_unified_v17/prior.py). Keep the same inputs, order, budgets, stopping conditions, generators, noise, seeds, evaluation, comparison methods and thresholds. Use the released sampler to replay the saved draws as a check. Compare both versions with the same starting rules. A failed fit stays failed even if the diagnostic finishes. Never average a single seed into a two-seed result.

## Reading the search

The [search plan](RANK_TRANSFER_PLAN.md) fixes the selection rule. For reproducibility use separate NumPy generators with seeds 20261222 plus the fit seed plus 1000 for random draws and 2000 for local perturbations. Reuse each bank across the checkpoints. Average the two normalized choices without rescaling their mean. Use absolute tolerance 1e−12 for pair ties and round the final list scores to 12 decimal places before breaking ties by parent ID. With no competing directions a rule cannot be scored. Keep each earlier favorable and adverse flag on its original study.

Store preferences and predictions for both versions before evaluating against the held disease. Report second studies separately. These are retrospective checks on familiar studies. Neither a numerical repair nor a successful control is evidence for a drug.
