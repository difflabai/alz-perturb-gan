# Does the mean shift transfer between GSE289721 libraries?

## Analysis plan

The original cell split mixed the four libraries in training and evaluation. This follow-up assesses whether a target's expression shift can be predicted in a library whose cells were excluded from fitting. Each fold holds out one entire library. SS001, SS002, AS001 and AS002 are the four evaluation units. Cells and targets within a library are dependent.

Use assigned cells from the six targeted conditions and the non-targeting control. Normalize each cell to 10,000 counts and take log1p. Select the 2,000 highest-variance genes, center, fit 30 principal components, and estimate their standard deviations using the training libraries in each fold. For each target and training library, estimate the target centroid minus that library's control centroid. Give the three training libraries equal weight when averaging these shifts.

The primary comparison is squared centroid prediction error on held-out, control-referenced shifts. Compare the matched target prediction with (a) zero shift and (b) the mean of the other training targets' shifts. A common expression displacement can beat zero without identifying which target was observed. Report these distances, target-identity rank and shift cosine, first averaged equally across targets in each library. Also compare empirical energy distance from held-out target cells to held-out control cells, before and after translating controls by each predicted shift. Use the same sampled cells in all arms, an unbiased energy-distance estimator, and at most 256 cells per group. The held-out controls anchor the measurement in a new library, so it requires access to control cells from that library. This analysis does not fit or score ParticleGAN.

This is an exploratory check on four libraries from one published experiment. Simple baseline transfer cannot establish transfer to new individuals or a learned model advantage.
