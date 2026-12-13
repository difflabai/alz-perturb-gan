# Which forecasts are useful to the regression?

13 December 2026. **Retrospective diagnostic.** The [ten-slot comparison](COVERAGE.md) in the bone screen found that a pair of ridge regressions could tie the best controller pairing. Both regressions used forecasts from the neural networks. This check separates the value of the neural forecasts from the way the controller generated preferences. These outcomes and the fixed-controller sensitivities are already known. None of these checks is a blind replication.

Use the same held families, warning thresholds and missing-outcome rules as the [five-slot design](DESIGN.md). Repeat the existing unit-penalty ridge after removing forecasts, using only the same initial training families. Keep the first observation, neighbors and ties by ascending InChIKey. Compare these four sets of features.

1. All forecasts, with ParticleGAN 0.18.0 cell profiles under ALZ Unified v17.
2. Drop the two forecasts using generated cell profiles.
3. Drop every forecast containing CellGemma, including its prefix, measured and generated inputs and mixed scores.
4. Drop every forecast containing a neural network. Retain three-neighbor, fingerprint and character-based RNA predictions, chemical similarity summaries, remaining prediction spread and the first measurement.

Recalculate the spread for each reduced set. Refit on all and half of the initial families. Save each ordered top ten and a third list combining the first five from each, skipping duplicates and filling open slots from the full training set's regression in order. Keep removals identical in both regression models. Compare against the first measurement and the original full regression. Confirm the previously committed choices. No controller reselection. No new measurements.

Commit the lists before joining outcomes. Report confirmed hits and upper counts, warnings, shared identities, distinct hit families and the worst change versus the original model after withholding credit for one family. Score the first five and the full ten. For bone include a conservative reading of both treated and control bars. For neurons show confirmation in all three runs. To flag neural inputs for follow-up on these historical data, require at least one extra confirmed hit beyond the network-free comparator’s upper bound at ten, at least two hit families, no extra warnings and a positive gain after removing credit for any one family. Require agreement across training sizes and the paired rule. Any proposed test still needs a relevant exposure and functional endpoint.
