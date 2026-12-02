# Astrocyte knockout ranking result

The run stopped at the development repeatability gate. Across 123 knockouts,
the two sequencing batches gave a Spearman rank correlation of 0.277 for
directional reversal (95% target-bootstrap interval 0.106 to 0.439, one-sided
target-shuffle p = 0.0007). The permutation criterion passed. The observed
correlation fell below the frozen minimum of 0.30. The correlation for signed
distance along the same signature was 0.262. Both batches are from one
experiment. The observed agreement supplies no independent donor replication.

We reserved 61 complete knockouts. Their responses stayed sealed. The run
used 0 GPU-hours and fitted no model. It yields no prediction-performance
estimate or therapeutic candidate. A separate raw-count calculation using
AnnData reproduced six development target-by-batch scores to within
1e-15 and independently reproduced both development rank correlations.

The [protocol](PROTOCOL.md) was committed at `999205a` and the tested
implementation at `b72cfe1`, both before reading the batch-specific outcomes.
The [run receipt](results/result.json) records input and code hashes.
The [score table](results/development_scores.csv) contains development targets
only. The [split](results/split.json) gives coverage and membership.

To reproduce the run from the repository root, use the checksum-pinned full
iAstrocytes H5AD from NeuroKO version 23260389 and a new output directory.
The release takes 7.47 GB. Python dependencies for the repeatability stage
are NumPy, SciPy and h5py. The optional model stage also uses CPU PyTorch.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B \
  cellgemma-alz/astrocyte-holdout/run_test.py /path/to/iAstrocytes.h5ad /path/to/new-output
python -B -m pytest cellgemma-alz/astrocyte-holdout/test_protocol.py tests/test_cellgemma_record.py
```
