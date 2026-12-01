# Does the mean shift transfer between GSE289721 libraries?

## Analysis plan

The original cell split mixed the four libraries in training and evaluation. This follow-up assesses whether a target's expression shift can be predicted in a library whose cells were excluded from fitting. Each fold holds out one entire library. SS001, SS002, AS001 and AS002 are the four evaluation units. Cells and targets within a library are dependent.

Use assigned cells from the six targeted conditions and the non-targeting control. Normalize each cell to 10,000 counts and take log1p. Select the 2,000 highest-variance genes, center, fit 30 principal components, and estimate their standard deviations using the training libraries in each fold. For each target and training library, estimate the target centroid minus that library's control centroid. Give the three training libraries equal weight when averaging these shifts.

The primary comparison is squared centroid prediction error on held-out, control-referenced shifts. Compare the matched target prediction with (a) zero shift and (b) the mean of the other training targets' shifts. A common expression displacement can beat zero without identifying which target was observed. Report these distances, target-identity rank and shift cosine, first averaged equally across targets in each library. Also compare empirical energy distance from held-out target cells to held-out control cells, before and after translating controls by each predicted shift. Use the same sampled cells in all arms, an unbiased energy-distance estimator, and at most 256 cells per group. The held-out controls anchor the measurement in a new library, so it requires access to control cells from that library. This analysis does not fit or score ParticleGAN.

This is an exploratory check on four libraries from one published experiment. Simple baseline transfer cannot establish transfer to new individuals or a learned model advantage.

## Reproduction

From the [GEO supplementary directory](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE289nnn/GSE289721/suppl/), extract `GSE289721_RAW.tar` into `paper_watch/data/gse289721/` and place `GSE289721_feature_ref4.csv.gz` in `paper_watch/data/`. The archive used here has SHA-256 `b49d35014f21ebe2b80324dd1f25536ab21b40a2d3fbe232a9fd63e5c6ba8a31` and the feature reference has SHA-256 `4b0188608f15b7466b89436c3c7a0a79b7ace2cce4c92e90f043f29af8f24608`.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python paper_watch/scripts/gse289721_library_transfer.py --out transfer.json
```

The four GEX libraries cross two experiments (XP1 and XP2) with vehicle and poly(I:C). All use the IMR90 cell line. A held-out library therefore shares its experiment with one training library and its treatment with another. [GEO sample metadata](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE289nnn/GSE289721/soft/GSE289721_family.soft.gz)

### Additional experiment-level check

The public sample sheet identifies XP1 (SS001, SS002) and XP2 (AS001, AS002). Also hold out both libraries of one experiment at a time. Fit the same projection on the other experiment, average its two within-library training shifts, and report the same scores separately for both held-out libraries. This asks whether an entire experimental run can be excluded, while still allowing a control reference in each evaluation library. With two experiments the comparison is descriptive.
