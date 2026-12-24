# Which errors can a frozen critic see?

Exploratory diagnostic, 24 December 2026. The [registered decision](results/decision.json) was already negative. Error increased with training in both JEPA fits. The raw-count arm had lower gene-space error than all compressed critics in the three-fold comparison. These observations motivated this analysis. No refits, model selection or change in the decision.

## Linear information loss

Before any nonlinear operation each learned encoder maps a standardized 2,000-gene vector through a linear layer with 128 outputs. PCA uses a linear map with 50 outputs. If a vector is orthogonal to all the rows of that map, adding it to a standardized profile leaves the linear outputs unchanged. This is an exact statement about this coordinate system. An arbitrary shifted vector need not be a physically attainable cell. The subsequent layers can lose additional information. The raw control observes raw-count moments, so it has no comparable linear projection on log profiles.

For each of the three checkpoints, use the full simulation mean. Project each difference between simulated and observed mean log expression, in training standard deviation units, onto each training-only row space by QR decomposition. Measure mean squared error both inside that space and in its orthogonal complement. Check that they sum to the full error. Use the registered donor and stage weights for held-out people. Also compare with the **training** means, averaging stages, folds and seeds equally. A large orthogonal fraction alone is unsurprising with this many genes. Use the same map to compare the errors of different generators. For JEPA and reconstruction repeat with the next encoder seed, wrapping 4 to 0. This alternative map saw the same training data and was outside the generating fit.

## A directly observable check

For each training split compute the 1st and 99th percentiles of the number of detected panel genes per real cell, using the nearest observed value. Compare the number and fraction outside those limits for held-out cells and for the 512 saved simulated cells per stage, fit and checkpoint. Compare the number of detected genes too. Use equal weight per person within stage, then equal stage weights. This describes diversity of measurements in the selected panel. A technical depth shift can also move these counts.

A smaller error in a model's own coordinates alongside a larger error elsewhere would be consistent with a critic blind spot. Neither these projections nor this probe evaluate the actual discriminator's loss or isolate the cause of failure.

## Follow the nonlinear transformation

Added after seeing the two error components and detection counts. JEPA's held-out error exceeded PCA both inside and outside the space spanned by JEPA's first layer. But this projection omits the normalization, nonlinearity and final compression that the critic actually sees.

Compare the same 512 simulation probes to measured cells using the *output* of the complete PCA or frozen encoder. Compare centroid and standard deviation errors within each coordinate system. Obtain training references from the mean of the donor-specific moments for that stage. For held-out cells compare with each person's moments, using the original weights. Use population standard deviations within each group. Retain the matched and adjacent encoder seeds, all three checkpoints and the full gene-space probe as a control for the smaller sample. The sample size per stage is fixed, but early probes include more cells sharing a bag. This is a marginal check of two kinds of inputs to the critic. It leaves out bag correlations, Fourier features and discriminator weights.

## Audit the donor errors

After seeing that the raw-count generator had the best overall error among generators, check how consistently it beats the measured predictors. Recompute donor errors from the private inputs and saved predictions, using a separate implementation in float64. Compare every final three-fold method against each other method with the same paired resampling rule. Show counts of people with lower errors. These additional intervals describe fixed predictions and are unadjusted for looking at multiple comparisons. They cannot qualify any mechanism, model or drug.
