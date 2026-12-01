# Donor-held-out check of the lysosome–DAM diagnostic

## Exploratory design, 2026-12-01

The SEA-AD readout centered and scaled each donor's PCs separately. This removes its centroid shift before scoring. The small reported centroid correlations therefore cannot distinguish a mean shift from a covariance change. Some donors appear in both regions, while the original label shuffles treat donor-region pairs as independent. The corrected check uses available public PsychAD MSSM microglial counts and its donor IDs. A clinical diagnosis contrast here differs from a SEA-AD pathology-stage contrast.

Use the PR's lysosome and DAM gene lists and report available genes explicitly. Normalize each cell to log1p counts per 10,000 over all measured genes. Keep control and Alzheimer donors with at least 50 cells. Set aside one half of eligible control donors by a deterministic randomized donor split. Fit reference gene means and scales and two-dimensional program-score means and covariance only on those controls, using 50 cells per donor. Use their fixed coordinates throughout. Per evaluation donor, sample 50 cells and split into two disjoint sets of 25. Estimate each donor's distance from the control reference on the first set and its within-donor Pearson correlation of the two program scores on the second. Compare centroid Euclidean distance with Frobenius distance between the two covariance matrices in these common coordinates. This asks whether an independent sample of the same donor reproduces an association with covariance deviation. These two interpretable baselines require no model fitting outside the reference controls.

Report per-diagnosis Spearman correlations and the covariance-minus-centroid difference, with paired bootstrap intervals over evaluation donors. Report the between-diagnosis mean held-out coupling difference with a two-sided donor-label permutation p-value and stratified donor bootstrap interval. Repeat the cell sampling for three fixed seeds, keeping the donor split fixed. Results are descriptive. Repeated seeds reuse donors, and diagnosis, library depth, postmortem covariates and cohort selection can affect both measures. This check does not fit a generator or qualify a default.

## Public MSSM result

The fixed split used 112 reference controls and scored 112 other controls and 284 donors with Alzheimer diagnoses. The source export capped each donor at 128 cells before this analysis. Ten of eleven lysosomal genes and all eleven DAM genes were present. CTSD was absent under its symbol and Ensembl ID. GBA was present under its current symbol GBA1. The result file records the exact panel and the input SHA-256. [PsychAD public source and sampling procedure](psychad_cross_disorder.md) · [CTSD gene record](https://www.ensembl.org/Homo_sapiens/Gene/Summary?g=ENSG00000117984)

| Cell-sampling seed | Alzheimer donors, centroid ρ | Alzheimer donors, covariance ρ | Covariance − centroid ρ, paired donor 95% interval | Alzheimer − control coupling, 95% interval | Two-sided donor permutation p |
|---:|---:|---:|---|---|---:|
| 0 | +.157 | −.075 | −.232 [−.388, −.084] | +.019 [−.028, +.064] | .450 |
| 1 | +.178 | −.029 | −.208 [−.356, −.054] | +.056 [+.007, +.104] | .024 |
| 2 | +.078 | −.007 | −.084 [−.233, +.064] | +.068 [+.021, +.113] | .006 |

Centroid distance tracked the independent coupling estimate more closely among Alzheimer donors on all three cell draws. The paired donor interval included zero on the third draw. The difference in mean coupling between diagnoses was positive each time, with substantial variation across draws from the same donors. The held-out controls had weak correlations for both distances. These results give little support for adopting covariance deviation as a preferred diagnostic in this PsychAD cohort. The [donor-held-out SEA-AD comparison](lysodam_seaad_donor_design.md) examines the original regions and their pathology-stage phenotype.

The primary reference covariance pooled the reference cells. A post-hoc sensitivity check averaged the individual reference donors' within-donor covariance matrices, matching the level at which each evaluation donor was scored. Alzheimer-donor covariance correlations were +.004, −.014 and −.003. The paired intervals for covariance minus centroid again excluded zero on the first two draws. All bootstrap intervals condition on the reference donors and selected cells. [Aggregate results, input digest and sensitivity](lysodam_psychad_result.json)

With Python 3.11, AnnData, NumPy and SciPy, run from the repository root using the public PsychAD MSSM export from the paper-watch data instructions.

```sh
PYTHONPATH=paper_watch python -m alztest.lysodam /path/to/psychad-mssm-microglia.h5ad
```
