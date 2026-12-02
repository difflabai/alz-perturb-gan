# Astrocyte knockout ranking protocol

Frozen on 2026-12-02 before calculating any batch-specific reversal ranks or
fitting a model. The PR 45 handoff specifies a repeatability gate, whole-target
holdout and a two-GPU-hour ceiling. The numerical thresholds, model and split
below are prospective choices for this execution. The historical pooled PR 45
scores were already public. They must not enter feature construction, training,
threshold selection or holdout selection.

## Population and split

Use the complete NeuroKO iAstrocytes version 23260389, MD5
`10abe464ca16bcaab07d644adcaae3ff`, and the SEA-AD astrocyte signature
committed at `6b79cde`. Exclude INT and other control labels. Require a unique
matching target gene column, at least 300 cells pooled as in PR 45, and at
least 100 cells in each of the two sequencing batches. Pool all guides to the
same target. Order eligible gene symbols by SHA-256 of
`astro-holdout-v1|` followed by the exact symbol. Reserve the first one third
(rounded down) as the test panel. Require at least 30 development and 20 test
targets. Assign panels solely from labels, gene names and coverage. Neither
the predictor nor the repeatability gate can read test knockout responses.

## Endpoints and gate

For each target and batch, sum raw counts, normalize to 10,000 across the
full library and take log1p. Subtract the same-batch INT pseudobulk. Align
the frozen signature by exact gene name. Select its 2,000 largest absolute
values among shared genes, following PR 45. The primary endpoint is the
cosine of the shift with the negative signature. A secondary signed
projection onto the negative unit signature describes the distance along
the same direction in assay units. A positive score points toward the
control side of the donor contrast. Neither endpoint measures restored
cell function. Use disjoint INT cells for readout and predictor features.
Sort control cell IDs within each batch by SHA-256 of
`astro-control-v1|` plus cell ID, alternating readout and feature halves
starting with readout.

On development targets only, compute Spearman correlation between the
two batches' primary scores. Stop if coverage fails, any required endpoint is
undefined, rho is below 0.30, or a one-sided wrong-target permutation test
gives p above 0.05. Use 9,999 permutations and the plus-one correction,
seed 20261202. The minimum rho requires a moderately reproducible ordering
even if weak agreement is detectable. Also report the projection correlation
and a two-sided percentile interval from 5,000 paired target bootstraps
(seed 20261203). These are descriptive and do not alter the gate. Two
sequencing batches do not establish biological replication across donors.
If the gate fails, record the stop without fitting or scoring any predictor.

## Prediction after a pass

Use only the INT feature half to describe a target that has never been
perturbed. In each batch, library-normalize each INT cell to 10,000 and
take log1p. Compute each target gene's mean expression and its Pearson
correlation with each of the top 256 absolute-signature genes, excluding
all screen targets from these 256 reference genes. Average both sets of
features equally across the two batches. Use zero for an undefined
correlation caused by constant expression. Transform features using
development means and standard deviations only. Each training label
is the unweighted average of that target's two batch scores. Fit the
cosine and signed projection as separate outputs standardized on the
development panel.

The primary model is a 257-input MLP, one hidden layer of 16 ReLU units,
two outputs, full-batch AdamW (lr 0.001, weight decay 0.01), 200 steps,
squared error. Average predictions across seeds 0, 1 and 2. Baselines
are the development mean (tied ranking), the mean outcome of the five
closest development genes by mean INT expression (gene symbol breaks
ties), and multi-output ridge regression with alpha 10 on the same features.
No hyperparameter search. Freeze all test predictions to disk and hash them
before aggregating or scoring test knockout cells.

Report test Spearman rho for each arm and endpoint. Give a constant ranker
zero ranking skill by convention and flag its exact correlation as undefined.
Claim unseen-target ranking on the primary endpoint only if the MLP rho
is at least 0.20, exceeds the best baseline by at least 0.05 and beats a
one-sided 9,999-permutation shuffle of whole target labels at p ≤ 0.05.
Use the same seed and plus-one correction as at the gate. Report an
exploratory paired target bootstrap interval and batch-specific agreement.
No significance or therapy claim for an individual gene follows from this
test. Stop after one test-panel evaluation. CPU is sufficient for this small
model. All GPU use, if any, is capped at two device-hours.
