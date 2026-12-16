# A failed fit is still a failure

We used [ParticleGAN 0.18.1](https://pypi.org/project/particlegan/0.18.1/) with the archived ALZ Unified v17 recipe on CPU, one thread and the MKL compatibility setting. We used the released package unchanged.

At full training size, seed 22 stopped at update 14 before producing a candidate. The [diagnostic](diagnostic.json) reproduced a failed factorization of one matrix in a batch of 64. All inputs were finite. The matrix should be positive definite after adding 0.001 to the diagonal, but rounding at the original precision left a negative eigenvalue. Recomputing the product and the factorization with double precision succeeded for that batch. This checks one calculation and does not test a modified trainer.

The [declared retry](MODELS.md) reversed the order of the same 24 examples. That changes which examples are drawn together. The reordered run finished. It is marked **Reordered diagnostic** throughout. Seed 251 finished in the original order. The adoption rule requires two successful original runs, so it cannot be met. We still check how both lists perform. At half training size seed 22 also stopped at update 20 and completed only after reordering. Full logs are in the run JSON files and all proposals are retained.

These are fixed research comparisons. There is no claim about patient outcomes. [Reproduce the failure](diagnose.py) · [Original proposal code](https://github.com/difflabai/copd-perturb-gan/blob/d94015db8be3ca81db437e7525c06a8b3c14fc02/research/treatment/repurpose/search.py)
