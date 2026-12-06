# Estimating how many participants had both outcomes

This retrospective experiment uses the participant splits and endpoints specified in the paired-response study. Their earlier results are already public. Freeze this analysis before calculating conditional predictions or comparing scores.

Give each forecaster the reserved randomized arm size and two favorable marginal counts, withholding linkage. Within the other half, estimate the odds ratio separately in each arm from its linked 2×2 table or from the corresponding frozen ALZ Unified v17 weights (primary and challenger). Classify the two generated coordinates at zero, average both seed tables equally, scale to the real training arm size and add 0.5 to all four cells before calculating the cross-product ratio. Apply the same correction to the empirical association. Use Fisher’s conditional noncentral hypergeometric distribution over feasible joint counts given the released margins. Compare each model with independence, empirical association and a discrete uniform distribution over feasible counts. Show logical bounds even when no model passes.

Score the observed count by negative natural log probability and absolute error of the expected proportion, weighting the two arms equally within each reserved half. A variant advances only if it strictly beats every simple reference on both measures in both halves. Singleton supports cannot distinguish methods. This exercise tests a reporting scenario within one dataset. It cannot validate transport to a different treatment or identify individual responders.

## Treatment decision

For donepezil escalation from 10 to 23 mg/day, extract the 24-week randomized study’s global, functional and tolerability outcomes. Track the analysis and completion denominators, withdrawal and last-observation imputation. Prefer directly observed overlap to modeled estimates and give feasible counts when linkage is absent.
