# Can we compare the models even with a complete set of tests?

16 December 2026. Follow-up to [the missing data replay](PLAN.md). Exploratory. The original top tens and their outcomes have already been seen. At ten we observed that changing generated inputs to measured inputs gave five identical sets out of six and a one-drug difference in the sixth. We also saw the small differences with example averages. We know the published study results, the sizes and positive counts below. We have not examined the new rank sweeps. Keep this plan separate from the original test and do not update medicines or select new winners.

## The original question

[The earlier protocol](../repurpose/PROTOCOL.md) requires both ParticleGAN runs to beat the best comparison method by two or more hits, among other conditions. For a given pair of lists with the same size, x picks unique to one side means a difference no larger than x, regardless of what the drugs do. Reproduce the [saved selections](../../rounds/2026-12-15-products/picks.json) and all 33 rank orders. Check every possible list size. Separate these contrasts.

1. Change only the three inputs using generated states, keeping the fitted weights. Compare the two ParticleGAN runs with their respective measured substitutes.
2. Test the proposal method by comparing each final run with its own example average, Gaussian and random searches. Keep all 27 original controls in the comparison with the strongest baseline.
3. Compare measured and generated inputs in the CellGemma, linked and full models and the two regression variants. Treat different runs and related controls as dependent.

Report the best possible margin for each run against all controls at a given list size, independent of outcomes. A tight upper bound for the weaker run is the minimum number of unique picks against any single control. It may not be jointly attainable by both runs. Check joint feasibility exactly at ten and whenever the margin of two first appears possible. This tests whether a design can discriminate at all. Moving the goalposts is not evidence of benefit.

## Where can we actually score them?

Take the original 24-hour gene test at 10 µM (440, 186 and 172 listed medicines). Unlike the blood-range task the archive provides all outcomes. A change in genes is not a functional or patient outcome. Reproduce each published top ten. At ten and for the whole ranking report how often newly added choices were hits, and which positives the lists dropped. Report top 5, 10, 20, 30, 50, 100 with the same budget per method. Also show all list lengths to guard against picking a favorable budget. A secondary view describes the top ten restricted to drugs tested at the lower level as well, reporting both readings at the same time, with no credit for missing outcomes. This smaller panel is selected, not a new test set.

We will use average precision on all measured labels (tie groups together), plus the complete fraction of positive–negative comparisons in the right order (ties count half). Treat either metric as descriptive. Compare with the strongest control after reselecting the control in each family resample, and with the paired substitutes and the example average. Resample complete held-out families together with replacement, 5,000 times with the original seed. Hold fitted models fixed. Report descriptive 95% intervals, ties and the chance of too few positives in the resampled panel. No significance search over list sizes, no added donors, no model training or inferred outcomes.

## What tests would settle a difference?

For the original 33 lists give the unresolved medicines unique to either side, which of them could get new tests under the published blood limits, whether a prior growth comparison can be reused under the latest checks and why others cannot. Distinguish one informative result from a fully settled comparison. Keep the completed and mixed entries separate. Record the missing observations for the closest direct comparisons before the broadest ones.
