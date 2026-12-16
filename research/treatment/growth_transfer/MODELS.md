# Growth model choices before fitting

16 December. The earlier comparison gave 912 eligible measurement pairs for 104 reserved medicines in 93 chemical families. We know aggregate findings in those archives. The development set has 991 pairs for 155 compounds across 152 families, with 160 warning rows. All other compounds without a reference or model features are ineligible. The new Sanger evaluation below is separate. We know which 8.5 compounds map to the registry. We have not calculated the outcomes on this roster.

## What counts as a failure?

We are testing whether the reported PRISM growth signal transfers to another lab. For the warning endpoint both signals are expressed as a percentage of control. Baseline verification only, no clinical interpretation. For each source, map each observed level to the closest eligible PRISM level within twofold. Ties favor the smaller level. Use only the closest external concentration per anchor in each source. Then keep the anchors with PRISM at least 80%. Count a warning if the external panel median falls below 80% of control. We also compare net growth when measured. Keep a matched compound’s protocols separate. For the full data and each source take equal weight per compound and equal weight per observation within compound. Use family bootstrap intervals on the held medicines (2,000 replicates, seed 20261216).

**Sanger.** Hold out all listed drugs from training even if only Sanger has measurements. Before fitting, count the possible measurements using the plate layout without any signal values. Require distinct valid well positions, six same-plate solvent controls with no concentration, and three blanks. Use GDSC2 as a fresh lab test with a minimum of 100 different cell models per protocol, compound ID and concentration. GDSC1 and all NC-0 controls are reported separately and never substituted for NC-1. For a new assay, use the CTRP source indicator as a fixed approximation because both use large cell panels and an endpoint relative to controls. No assay adjustment based on external responses. The closest valid PRISM combination is the unit. If a predicted point lacks enough final observations report it as missing, keep all ten picks with missingness bounds. No replacement picks. Show results separately for exact structures lacking the parent ID and for conflicting parent IDs. Do not include either in the main test.

## Sixteen estimates, one decision

Before fitting, add all 593 listed compounds to the structure comparison and exclude any development family joined by the original connectivity, scaffold or Tanimoto rule. Sort development families by SHA-256 of the text `transfer-20261216|` and family ID, assign to five folds in rotation, and use nested prefixes of that order for learning curves. Give each medicine total weight one in fits. No cross-validation score is computed from a training observation in its own family. Keep study labels out of the predictors. All drugs use one shared model. Include log concentration, distance to the measured PRISM level, screen and the observed PRISM distribution. Compare

1. Overall training prevalence.
2. A logistic regression on log10 external level alone.
3. Logistic on source and concentration, including displacement from the PRISM level.
4. Logistic on the PRISM median alone.
5. Logistic on the proportion of PRISM lines below 80%.
6. Logistic on the PRISM distribution, source and concentration at this level.
7. Logistic adding all eight PRISM levels for this compound.
8. Shallow boosted trees on the same features.
9. A ridge predictor of the warning from PRISM features, source and concentration.
10. The same model plus Morgan fingerprint similarity.
11. Plus ChemBERTa in place of the fingerprint.
12. Plus the mean similarity across our three assay networks.
13. Plus the CellGemma drug prefix.
14. Plus CellGemma on measured profiles.
15. Plus CellGemma on ParticleGAN profiles.
16. Plus the mean of all six drug kernels.

Use the prior hashed features, subtract each CellGemma blank and average similarities over contexts available to both medicines. An absent context contributes no comparison. Center non-fingerprint chemical and context vectors on training medicines within each context. The base ridge kernel is standardized features divided by their count. Add the drug kernel multiplied by one plus a Gaussian similarity in log10 level with width one. Use diagonal penalty 0.25. Other continuous covariates use training means and standard deviations. Impute missing values with training means and include missing indicators for curve and lung values. Logistic C = 1, intercept unpenalized. Boost 70 rounds, learning rate 0.05, seven leaves, L2 1, minimum 12 rows per leaf, no early stopping. Clip predictions to the unit interval.

Use the development predictions to fit a second-stage linear ridge (penalty 0.1, intercept) across the first 14 components, excluding both mixtures with generated cells. Also fit a full stack. Select ParticleGAN examples and proposals using minimum weighted squared error, in seed order on ties. Use seeds 22 and 251, softmax scale 4 and the [existing search implementation](../repurpose/search.py). Compare 24 uniform and 24 covariance-matched Gaussian samples per checkpoint. Preserve failed runs, with one reversed example-order retry marked as a diagnostic only. Use the 1,200-step sample at each seed as the primary challenge. Record the best component and any best checkpoint based solely on development. Check learning at each size with and without the models, holding back evaluation data until choices and predictions have been frozen.

For ranking baselines in addition to calibrated probabilities, include largest level first and smallest PRISM median first. Distinct drug, highest score, then key, lower PRISM level, lower external level, source. K = 10 in each case. A warning in ten means that an actual second screen would have exposed a potential problem. It never means that the drug improves disease. Fit, select and publish the ten-item lists before joining held responses. Record exposures on the actual plans separately, including a warning at an unrelated level as unrelated.

The layout check before fitting found 192 eligible GDSC2 queries for 34 listed drugs (33 families). Thirty-three of those drugs have earlier comparisons too. This tests a different laboratory and the same held-drug rule. The outcomes from those 192 queries are outside all fits and will stay out of model selection.

For a positive semidefinite drug kernel, use a weighted sum of available common contexts, dividing by the geometric mean of the two context counts. No common context contributes zero. A self-comparison has unit similarity. The linear ridge term adds training-standardized same-level distribution statistics to eight per-drug medians, fractions below 80% and A549 values. Standardize using weighted moments and fit the intercept via weighted centering. Curves at reduced sizes use the same internal family folds, 16 components, unweighted ensemble and two-stage stacks. We also repeat the ParticleGAN runs at those sizes. The main tests use only full-size fits. The earliest action for an omitted growth measurement remains direct verification in the relevant tissue. For example, a growth warning near bortezomib would come before trying to establish that it slows bone loss without impairing bone formation.
