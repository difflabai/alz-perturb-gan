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

## Results on the original regions

Six unique Not AD/Low donors fitted each regional reference. The evaluation included 23 High and six other Not AD/Low donors. Twenty-one of these 29 evaluation donors contributed both regions. AnG had 23 High and six evaluation controls; LEC had 16 High and five evaluation controls. The files contained 10,279 AnG and 11,791 LEC Immune cells before diagnosis and eligibility filtering. All 22 named markers were measured.

On primary draw 0, GBA had zero variance in the LEC reference-control sample. Its standardized lysosome score was undefined under the recorded rules. The other primary draws completed. Neither distinguished centroid from covariance deviation among High donors. The sensitivity retained all 22 markers using the additional cells from the same six reference controls. Its paired donor intervals spanned zero on every draw, and its estimated pathology contrast changed sign across draws.

| Control gene scale | Cell draw | High centroid ρ | High covariance ρ | Covariance − centroid ρ, paired donor 95% interval | High − Not AD/Low coupling, 95% interval |
|---|---:|---:|---:|---|---|
| 25 cells per donor | 0 | — | — | Undefined, LEC GBA | — |
| 25 cells per donor | 1 | .013 | .168 | +.155 [−.545, +.826] | +.069 [−.074, +.220] |
| 25 cells per donor | 2 | −.317 | −.308 | +.009 [−.543, +.532] | +.067 [−.093, +.233] |
| All fit cells, donor weighted | 0 | −.251 | .082 | +.333 [−.274, +.930] | −.107 [−.264, +.055] |
| All fit cells, donor weighted | 1 | .030 | .155 | +.125 [−.555, +.832] | +.087 [−.056, +.234] |
| All fit cells, donor weighted | 2 | −.254 | −.126 | +.127 [−.536, +.746] | +.043 [−.117, +.211] |

The original regions provide little precision for choosing a readout with this split. The bootstrap intervals describe variation in evaluation donors conditional on the reference donors and cell draw. Six evaluation controls give a particularly coarse ranking. Every sampled bootstrap correlation was finite on these runs. The separate PsychAD analysis used larger donor groups, a diagnosis phenotype and different expression measurements. [Input digests, regional estimates and donor permutations](lysodam_seaad_donor_result.json)
