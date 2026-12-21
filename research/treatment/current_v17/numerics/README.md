# Why some searches stopped

ParticleGAN 0.19.0 sometimes stopped in the middle of training on finite examples. A small number added for stability vanished when the numbers were large. Changing the precision of that calculation let us test the failure on the same data without changing the search budget.

[All failures](failures.json) · [Released search](../ITERATION_PLAN.md) · [Repair plan](../PRECISION_PLAN.md) · [Fit records](../iteration/precision/fits.csv) · [Merged fix in ParticleGAN 0.19.1](https://github.com/HyperGAN/ParticleGAN/pull/760)

The [current release](../RELEASE.md) includes the fix. To reproduce the original error use the [0.19.0 environment](../../requirements-0.19.0.txt).

## Reproduce the error

Follow the [study setup](../ITERATION.md#replay). Run the following in `research/treatment/current_v17` with the **unmodified** package. This can take several minutes on CPU.

```sh
python -B precision_probe.py --check
```

The probe rebuilds each example set from its training split, then trains only the failed models. It requires the same input hash, earlier samples and failing update as the original run. It captures the finite 64 × 16 × 16 batch in the failed call and factors the same product in two precisions. The report records zero-based failed rows and the number of diagonal additions that left the value unchanged. Diagonal loss alone does not imply failure. The comparison describes failing steps only.

The first osteoporosis failure was at step 402. An initial diagnostic imported Torch before NumPy. It reproduced that step with 567 lost additions and a failure on row 62, as recorded in the plan. Repeating it with **the study's import order**, NumPy before Torch, reproduced the saved step 300 sample exactly and found 603 lost additions and a failure on row 63. Both versions have finite inputs, and all rows factor in double precision. Use the checkpoint-matched probe for the counts. Deterministic Torch settings do not guarantee bitwise agreement between different environments.

## What changed

Unified v21 computes a product of a whitened matrix and its transpose, then adds 0.001 to its diagonal before Cholesky factorization. In the failing example the largest diagonal exceeded five million. Rebuilding the product from the whitened input in float64 preserves the addition. Converting an already rounded product cannot recover missing bits.

The [source change](pg019-burg.diff) applies only after a linear algebra exception on CPU or CUDA float32 in the exact Burg calculation. It recomputes the batch in float64, keeps differentiation through the product and factorization, and returns the original loss and diagnostic types. The formula, shift, examples and learning rate stay fixed. A second error is still a failure. A successful float32 factorization takes the old path even if it is poorly conditioned.

[Preparation](../precision_package.py) verifies the wheel, the patch, the changed file and all 279 unchanged Python files in a temporary directory. The installed package stays unchanged. [ParticleGAN license](ParticleGAN-LICENSE). This local diagnostic cannot replace the released result or establish that any drug works.
