# Can the v17 fit finish without changing the loss?

22 December 2026. During the [distance check](RANK_TRANSFER_FIX.md) we reproduced a second failure. For the Alzheimer’s test the spacing change let seed 22 complete. Seed 251, which had finished on the release, stopped at update 334 with the spacing change. In both failures the matrix inputs were finite and the same formula succeeded in double precision. We have not examined the new test scores.

## One more numerical check

Use the [existing v21 precision safeguard](https://github.com/HyperGAN/ParticleGAN/blob/v0.19.1/particlegan/_unified_v21/prior.py) in the v17 calculation. Start from the 0.19.1 wheel. In the exact calculation only, if single precision Cholesky fails, reconstruct the matrix from the original inputs in double precision and keep the same 0.001 diagonal addition. Keep the gradient path and return single precision. If the second calculation fails, report the failure. Keep all other settings from the [original test](RANK_TRANSFER_PLAN.md).

* **Precision** adds the safeguard to the release. **Combined** adds it to the spacing change. Keep these two diagnostics separate from the release and the spacing test.
* In each diagnostic run both seeds for the main search and the synthetic control. Also rerun **both seeds** of any other comparison where its original version stopped early. Do not assign a rerun to an untested seed. Do not choose between versions based on the result.
* Require identical training data and identical saved weights and draws for every checkpoint completed before the error. Require fully successful controls to replay exactly. Record full new choices and predictions before checking outcomes. Use the same comparisons, places, endpoints, thresholds and missing-data rules throughout.
* Keep the release as the primary result. An unavailable paired choice remains unavailable. A different run can show if the repair merits further testing. It cannot qualify the original run.
