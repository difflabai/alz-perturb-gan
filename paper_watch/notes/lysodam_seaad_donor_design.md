# Donor-held-out lysosome–DAM check in SEA-AD

## Analysis choices, recorded before scoring on 2026-12-01

Apply the two-program baseline comparison from the exploratory PsychAD follow-up to the original AnG and LEC Immune populations. Use their provided log2-transformed expression and the historical lysosome and DAM gene lists. Use the same available gene set in both regions. Require GPNMB and at least 16 of 22 markers as in the original threshold. Report included genes. Compare High AD neuropathological change versus Not AD/Low. Exclude Intermediate. This follow-up examines the utility of the competing baselines. It does not train a new ParticleGAN.

Retain the historical minimum of 25 cells per donor and region. In each of three cell draws (seeds 0, 1, 2), sample 25 cells per eligible donor and region, with 12 to estimate the centroid and covariance deviations and the other 13 to estimate the signed within-donor program correlation. Reserve one half of eligible control donors using a fixed seed-0 permutation of sorted donor IDs across both regions; assign both regions of a donor to the same side. Fit gene means and scales, program means and the average within-donor covariance matrix separately for each region using only its reference controls. Require three reference controls per region. Reject undefined program scores or donor coupling rather than silently imputing them.

Score each held-out donor's centroid and within-donor covariance relative to the region's fixed two-program reference. Average each metric across a donor's available regions before inference so a repeated donor contributes one observation. Report unique donors and counts per region. For each pathology group, calculate the Spearman correlations of centroid and covariance distance with signed coupling and the paired donor-bootstrap 95% interval for their difference. Compare mean coupling of High versus Not AD/Low donors using a stratified donor bootstrap and a two-sided donor permutation test. Use 2,000 resamples as for PsychAD. Regional correlations and donor counts are descriptive. The input has few qualifying control donors, 12-cell covariance estimates are noisy, and pathology and region availability may be associated. Cell draws reuse the same donors.

The original program-gene and annotation conventions are described in the [SEA-AD readout](seaad_lysodam_coupling_readout.md). Results use the public Allen Brain Cell Atlas SEA-AD Multiregion 10X matrices (20260630) and their matching cell, taxonomy and donor tables. The CLI expects the filenames documented in the [paper-watch loader](../alztest/data.py). Run it from the repository root with Python 3.11, AnnData, NumPy, SciPy and pandas.

```sh
PYTHONPATH=paper_watch python -m alztest.lysodam_seaad_donors /path/to/seaad-data
```

## Reference-scale sensitivity specified after the first computation stopped

At least one historical marker had zero spread in the sampled 25-cell-per-control reference, so its declared z-score was undefined. Preserve that failure for each affected seed and name the markers and region. For a sensitivity analysis, estimate each marker's mean and variance from **all** available cells of the same reference controls in the same region. Give each control equal total weight when estimating both moments. Omit a marker only if its reference variance remains zero and list it explicitly; require at least 16 of the shared markers and GPNMB for each region. Keep the primary 25-cell draws for program centroids and within-donor covariance, the original evaluation donors, the 12/13 split, and all subsequent scoring. This choice was made after the first scale failure and before inspecting any association estimates.
