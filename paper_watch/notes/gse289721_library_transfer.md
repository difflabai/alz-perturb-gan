# Does the mean shift transfer between GSE289721 libraries?

## Results

The published files yielded 12,751 assigned cells across six targets and a non-targeting control. When one library was held out, matched-target shifts had lower squared centroid error than the average shift of the other five targets in all four libraries. Their mean rank was 2.29 among the six candidate target shifts. Zero shift still won in both XP1 libraries. Across all four libraries, the matched-target error averaged 1.155 and the zero-shift error averaged 1.067.

When both libraries from one experiment were held out, zero shift won in all four evaluations on both squared error and energy distance. The average cosine between the matched training shift and observed shift was −0.023. Target identity carries some information when another library from the same experimental run contributes to training. The pooled-cell result does not establish a transferable shift across the two runs.

| Held out | Evaluation library | Zero shift error | Other-target error | Matched error | Zero-shift energy | Matched energy |
|---|---|---:|---:|---:|---:|---:|
| One library | AS001 | 1.043 | 0.998 | 0.901 | 0.126 | 0.106 |
| One library | AS002 | 1.938 | 1.979 | 1.687 | 0.240 | 0.206 |
| One library | SS001 | 0.569 | 0.966 | 0.766 | 0.074 | 0.095 |
| One library | SS002 | 0.719 | 1.395 | 1.266 | 0.090 | 0.153 |
| Entire experiment | AS001 | 0.917 | 1.247 | 1.381 | 0.105 | 0.177 |
| Entire experiment | AS002 | 1.696 | 2.145 | 2.105 | 0.211 | 0.270 |
| Entire experiment | SS001 | 0.607 | 1.506 | 1.551 | 0.086 | 0.215 |
| Entire experiment | SS002 | 0.616 | 1.725 | 1.829 | 0.085 | 0.250 |

Each value averages the six targets equally. Lower is better for both scores. Comparisons between arms within each row share the same fitted coordinate system. Experimental runs had unequal cell counts, and holding out an entire experiment reduces the number of training libraries from three to two. These comparisons do not isolate the cause of the performance difference. [Per-target library results](gse289721_library_transfer.json) · [Per-target experiment results](gse289721_experiment_transfer.json)

## Analysis plan

The original cell split mixed the four libraries in training and evaluation. This follow-up assesses whether a target's expression shift can be predicted in a library whose cells were excluded from fitting. Each fold holds out one entire library. SS001, SS002, AS001 and AS002 are the four evaluation units. Cells and targets within a library are dependent.

Use assigned cells from the six targeted conditions and the non-targeting control. Normalize each cell to 10,000 counts and take log1p. Select the 2,000 highest-variance genes, center, fit 30 principal components, and estimate their standard deviations using the training libraries in each fold. For each target and training library, estimate the target centroid minus that library's control centroid. Give the three training libraries equal weight when averaging these shifts.

The primary comparison is squared centroid prediction error on held-out, control-referenced shifts. Compare the matched target prediction with (a) zero shift and (b) the mean of the other training targets' shifts. A common expression displacement can beat zero without identifying which target was observed. Report these distances, target-identity rank and shift cosine, first averaged equally across targets in each library. Also compare empirical energy distance from held-out target cells to held-out control cells, before and after translating controls by each predicted shift. Use the same sampled cells in all arms, an unbiased energy-distance estimator, and at most 256 cells per group. The held-out controls anchor the measurement in a new library, so it requires access to control cells from that library. This analysis does not fit or score ParticleGAN.

This is an exploratory check on four libraries from one published experiment. Simple baseline transfer cannot establish transfer to new individuals or a learned model advantage.

## Reproduction

From the [GEO supplementary directory](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE289nnn/GSE289721/suppl/), extract `GSE289721_RAW.tar` into `paper_watch/data/gse289721/` and place `GSE289721_feature_ref4.csv.gz` in `paper_watch/data/`. The archive used here has SHA-256 `b49d35014f21ebe2b80324dd1f25536ab21b40a2d3fbe232a9fd63e5c6ba8a31` and the feature reference has SHA-256 `4b0188608f15b7466b89436c3c7a0a79b7ace2cce4c92e90f043f29af8f24608`.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python paper_watch/scripts/gse289721_library_transfer.py --out transfer.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python paper_watch/scripts/gse289721_library_transfer.py --holdout experiment --out experiment.json
```

The four GEX libraries cross two experiments (XP1 and XP2) with vehicle and poly(I:C). All use the IMR90 cell line. A held-out library therefore shares its experiment with one training library and its treatment with another. [GEO sample metadata](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE289nnn/GSE289721/soft/GSE289721_family.soft.gz)

### Additional experiment-level check

The public sample sheet identifies XP1 (SS001, SS002) and XP2 (AS001, AS002). Also hold out both libraries of one experiment at a time. Fit the same projection on the other experiment, average its two within-library training shifts, and report the same scores separately for both held-out libraries. This asks whether an entire experimental run can be excluded, while still allowing a control reference in each evaluation library. With two experiments the comparison is descriptive.
