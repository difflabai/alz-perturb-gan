# Does keeping the older settings hide an improvement?

20 December 2026. The [explicit label test](LABELS.md) fixed a problem recovering group differences. We kept the Alzheimer’s training settings when we changed recipes. The [release](https://github.com/HyperGAN/ParticleGAN/tree/v0.19.0) uses different settings. Here we test what those changes buy on the same donors. The earlier outcomes are known, so this is a retrospective comparison.

## What stays the same

Use ParticleGAN 0.19.0, its default Unified v21, the current [component loop](label_fit.py), equal donor weighting within each group, 32 draws per group per update, seeds 22 and 251 and the three existing training projections. Keep the Alzheimer’s architecture, 16 latent dimensions, 64 particles and budget of 3,000 updates in every run. Keep the declared recipe horizon at its default of 7,000 throughout. Report 750, 1,500 and 3,000, judge the last. This tests recipe defaults at fixed capacity and cost. It does not test the much larger example batch or particle count. No label inference from the particle ID.

## Change one thing at a time

| Name | Comparison settings (eps, rho) | Added noise (sigma) | Initial particle table |
| --- | --- | ---: | --- |
| Existing v21 mixed | 0.35, 6 | 0.15 | Random |
| geometry | 0.10, 3 | 0.15 | Random |
| plain | 0.35, 6 | 0 | Random |
| default | 0.10, 3 | 0 | Random |
| example | 0.10, 3 | 0 | Deterministic |

Use the unmodified recipe factories. The default row calls `get_recipe` with only the three size arguments and `make_prior()` with no overrides. The last row also adopts the particle initialization from the [public example](https://github.com/HyperGAN/ParticleGAN/blob/v0.19.0/examples/pytorch_loop.py). Verify the matched implementation against saved v21 mixed results. Evaluate all 64 centers per group. Use the same protocol in all three projects.

## Decide before scoring

1. Check all four changes on the [same known difference and null](LABEL_PLAN.md). Both seeds must recover a size from 1.4 through 2.6 with direction cosine at least 0.90, and less than 0.50 for identical groups. Share the deterministic control results across projects. Retain failures. Fit human data only for qualifying settings.
2. Verify the training projection hash for each split. Store predictions, final networks and particle tables and commit before comparing held donors. Score each project separately. Keep any external samples separate. Reproduce all nine [previous comparisons](labels/scores.csv). Count biological donors once, never per cell, split or initialization.
3. The primary question is whether the default row beats the existing mixed v21 and the other eight baselines. Use the [same decision rule](LABEL_PLAN.md) for each new row. Require lower average errors on **both** the group difference and the whole distribution against **each** baseline, and lower errors on two or more of three held splits for each comparison. Average the two seeds within a split. When external data exist require both average errors there to improve too. Report all changes even if none pass. The other three rows help explain any difference. Do not select a checkpoint, change a threshold or pool across projects.
4. Only a passing method could advance to a separate test of drug prediction. These measurements alone cannot show a benefit for people.
