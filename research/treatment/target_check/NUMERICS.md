# Numerical sensitivity check

16 December 2026, **after fitting and before joining the new orders to measured results**. The earlier reports already published the individual outcomes. We inspected the failures and the source code for the released implementation.

Our primary run used ParticleGAN 0.18.1 with the unmodified ALZ unified_v17 settings. Nine of twelve 1,200-step searches finished with the planned retry allowed. The first seed without protein features failed twice for Alzheimer’s and osteoporosis. The second seed with the protein features failed twice for osteoporosis. We keep these as failed primary searches. The primary comparison cannot be won in these two studies. The independent baselines and all completed comparisons remain usable.

We traced an osteoporosis failure to a Cholesky factorization of a 16 × 16 matrix in the [unified_v17 prior](https://github.com/HyperGAN/ParticleGAN/blob/v0.18.1/particlegan/_unified_v17/prior.py). It forms a product of a matrix with its transpose and adds 0.001 to the diagonal. In exact arithmetic this gives a positive definite matrix. Forming the product in single precision can lose that property. Higher precision on a product already rounded to single precision is insufficient.

## Separate diagnostic

For every primary search that failed twice, replay the original example order with no additional retries. Work in a local context for this one calculation only. If the original factorization throws a numerical error, verify the shape and formula, recompute the product of the original factors, symmetrization, diagonal term and Cholesky in double precision and return the result in the original precision. Stop for nonfinite values, a changed implementation or a different error. Retain the original wheel, step schedule, regularization, model and controls. Report unsuccessful attempts and all numerical repairs including the first affected step and the matrix scale. Preserve early checkpoints including those made before the original failure.

Verify recovery on an input that fails in single precision, test finite gradients, and require that the fallback is never used on a well-conditioned example. Require successful replay of every retained prediction. The supplementary orders are frozen separately before scoring. This experiment is not a way to select a different primary result. It tells us whether the missing model comparisons can be calculated and whether the change affects the conclusion.
