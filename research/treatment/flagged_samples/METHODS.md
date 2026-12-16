# Locked prediction details

16 December, before fitting. Only development outcomes were joined to the input vectors. We know the original outcomes from earlier work. In development the correlation between the flagged and passing score was 0.43 for the lung screen and 0.24 for bone. This motivates testing a linear recalibration and a second check using the whole RNA profile.

## Information known when requesting a repeat

We have 1,112 training comparisons for 190 chemicals in 188 families for lung, and 344 for 91 in 91 families for bone. Fit components separately for the two studies. Use only the first (25%, 50%, 75% or 100%) of development families ordered by a fixed SHA-256 hash, rounding up. Within each prefix, assign consecutive families cyclically to five folds. Refit on that prefix for the listed medicines. No listed families enter either study’s training.

1. Training mean.
2. Technical baseline. Fit ridge regression to log concentration, plate count, project (REP), well position, edge, availability and number of controls, count mean and variability, log p, intensity spread, slope, dynamic range and inverse level from the source quality table. No drug gene score.
3. Direct flagged score without correction.
4. Subtract the mean solvent pattern on each plate with four or more usable solvent wells. Keep the original measurement on the other plates.
5. Fit a slope and intercept to the raw flagged score.
6. Ridge regression using technical features and the mean profile’s score, corrected score, standard deviation across genes, range of plate scores and their extremes.
7. Small histogram gradient boosted tree model on the same features.
8. Ridge regression with a similarity kernel on the same features and the full 978 measured RNA changes, centered per profile and scaled to unit norm. Give extra weight to similar log concentrations.
9. As in 8 with a molecular fingerprint replacing RNA.
10. Use ChemBERTa embeddings instead.
11. Use the three pre-existing assay representations.
12. Use CellGemma’s drug context before the cell input.
13. Use CellGemma with the original disease cells.
14. A slope and intercept on the score against the separate ParticleGAN-reconstructed direction.
15. As in 13 with the ParticleGAN-generated cell context.
16. Use the average of the six chemistry and pretrained kernels.

Use the [locked representations and training-only centering](../growth_transfer/model.py). Where archived features are absent, use component 6 for 9–13 and 15–16. Equal weight per training drug. Ridge penalties of 0.25 on standardized covariates or kernels, unpenalized intercepts. Clip estimated cosines to [−1,1]. No threshold tuning. Fit 16-way mixtures to development predictions only, with equal study weight and equal drug weight within each study. The linear stacks use ridge with penalty 0.01 and an intercept. The stack without generated inputs omits 14–16. Use softmax of four times each proposed weight for the other searches. Each proposal gets the same development loss. Select the best of the 24 proposals **at each checkpoint**. No selection using reserved data. Numerical restarts stay separate.

## What to report

Use all eligible held comparisons to report errors. Use ten distinct drugs per list with the tie rule in the [plan](PLAN.md). Compare the same predictions within range, with two or more passing plates and with both restrictions. Freeze those lists before scoring. A hit means the measured average of accepted plates at the chosen concentration crossed the same [fixed threshold](../individual_wells/cutoffs.csv) as the original well review. Use the full-data in-range choices in the shared rounds for each eligible disease. Every concentration is a possible lab comparison and never counts as another medicine. Accuracy at a single concentration on its own cannot meet the original two-level decision rule.
