# Does the effect of starting treatment predict the effect of continuing it?

Compare continuing established treatment with randomized withdrawal. The reference frame is mean ADAS-Cog change from withdrawal randomization, continuation minus withdrawal, points. The panel is GAL-USA-5. This is a retrospective comparison of named published trials. Some results were known when selecting the question. It provides no prospective estimate of model-selection performance.

Exclude GAL-INT-2 (Rockwood 2001), the parent of GAL-USA-5. GAL-USA-11 tied withdrawal to prior dose. Keep it outside scoring.

Use the parent development split, the ALZ Unified v17 recipe, both settings, both seeds and 3,000 updates per fit. Use equal study contributions as in the parent experiment. Refit after removing overlapping parent trials. Use existing checkpoint weights where the development set is unchanged. The null effect, pooled median and condition-specific shrunken median are fixed comparators. All predictions are frozen without reading the withdrawal outcome table. Baseline risk at withdrawal is used only to express observed relative effects on an absolute scale, never as a predictor in fitting.

Score absolute error on the declared scale. Count each randomized withdrawal cohort once. Keep endpoints with different scales, materially different comparisons and exploratory subgroups in the clinical discussion. A stronger model would need replication in additional independent withdrawal cohorts before it could guide continuation. These aggregate data cannot rank individuals or establish that withdrawal is safe for a particular patient. [Study identities, scale and inputs](design.json)
