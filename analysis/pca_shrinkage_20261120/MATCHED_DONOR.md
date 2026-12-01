# Does the fold 0 projection result repeat within the same donors?

The fold 0 TRAIN-versus-oracle comparison mixes projection effects with
differences between donor populations. This exploratory follow-up uses the
existing three repeats of three development folds. The following analysis was
specified before computing its numerical results.

- Compare the same 37 donors in each repeat. Each donor supplied cells to two
  feature bases and was held out of the third. In each basis compute the
  within-donor SD at each PC rank, averaging the frozen 24 deterministic
  subsamples of 64 cells per donor. Take the natural log and average ranks
  within PCs 1–10, 11–30 and 31–50.
- Estimate the change when the donor is held out using additive donor and fold
  fixed effects within each repeat. If late-rank spread contracts much more
  than early-rank spread, the fold 0 rank pattern repeats after accounting for
  which donors were measured. This tests the whole fitted feature space,
  including its gene panel, PC directions and scaling. PC ranks can correspond
  to different directions across folds.
- Separately compute log(median generated donor SD / mean real SD) for default
  EMPF in each fold's own basis on its held-out donors. Use both retained seeds,
  the original CPU pilot archive and the 17 retained CLI archives. Check the
  pilot against its stored result. If the top-rank deficit and the paired
  feature-space contrast are similarly large, the fold 0 scale argument does
  not generalize.
- Report three repeat estimates and the range of model deficits across fits.
  All repeats use the same 37 development donors. Report variation across
  repeats descriptively. This comparison cannot partition a generator error
  into causal components and supplies no new validation donors.
