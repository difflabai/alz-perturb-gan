# Exploratory follow-up on the 17 development fits

The fold 0 / seed 0 pilot showed lower SD interval scores with quarter
contraction on PCs 1–30 and higher scores on PCs 31–50. The 17-fit confirmation
has already published the all-PC comparison. Its gate and its score remain
fixed. This follow-up asks whether the pilot's block pattern repeats and
whether it improves interval predictions for real donors.

Compare the raw and original split-calibrated SD scores of the matched CPU
A (half contraction) and B (quarter contraction) by the three pilot blocks.
Evaluate one hybrid with a rule fixed from the pilot: take A's intervals for
all 50 means and the last 20 SDs, and B's intervals for the first 30 SDs.
Use the same rule for raw, split and leave-one-donor-out intervals. Compare
symmetric and separate-tail leave-one-donor-out SD correction from PR #20,
fitted within each fold/seed using the other held-out donors' first observed
bag. Each donor's evaluation includes the same 24 fixed subsamples as the
original score. Check each pure arm against the published aggregate scores.

Exclude the pilot from all summaries. Report the 17 equally weighted fits,
separate seed results, the original three fold repeats, and paired results
averaged within donor identity. Track SD and combined interval score and
coverage. Compare with the original empirical reference where available,
identifying the calibration used in each arm. The overlapping training sets,
development donors and streams make these descriptive comparisons. The
hybrid predicts marginal intervals on summary coordinates. Demonstrating
improved cell generation would require a separate generator evaluation.
