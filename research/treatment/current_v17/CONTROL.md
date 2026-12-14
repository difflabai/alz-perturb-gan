# What changed when each group got its own generator?

**Fitting two models recovered the known group difference. Direct training means were still more accurate.** This is a reproducible control for the way we use ParticleGAN 0.18.0 with the ALZ Unified v17 recipe. It makes no claim about other training recipes or the package as a whole. [Original test plan](BALANCE.md) · [Control at seed 22](balance_22.csv) · [Control at seed 251](balance_251.csv)

We generated two groups with a known distance of 2 between their means, using matched Gaussian noise. The same experiment with a true distance of zero tested for an invented difference. The table shows the end of training, in the order seed 22 / seed 251. Smaller energy scores denote closer distributions.

| Training | Estimated distance for a true 2 | Direction cosine | Estimated distance for a true 0 | Energy on shift |
| --- | ---: | ---: | ---: | ---: |
| Same prediction for both groups | 0 | Undefined | 0 | 2.024 |
| Empirical distribution per group | 2.000 | 1.000 | 0 | 1.909 |
| One conditional model, alternating batches | 0.010 / 0.039 | −0.544 / 0.983 | 0.003 / 0.004 | 2.072 / 2.073 |
| Separate fits, half the steps per arm | 2.109 / 2.042 | 0.999 / 1.000 | 0.084 / 0.118 | 2.074 / 2.000 |

At 3,000 total updates, only the separate fits passed both generation criteria. Each arm saw 96,000 examples in both training approaches. Separate fits have twice the weights and support locations, matched starts and the same within-arm random stream. Even on this easy task they distort the distribution more than the empirical baseline does. The empirical groups share the same sampled noise by construction. Exact empirical recovery of the shift is expected here.

## Why there is no result for a third approach

We attempted mixed batches of 32 rows per label. In the first generator update 64 draws included 41 distinct support points for seed 22 and 39 for seed 251. In both cases eight support points were sampled with both labels. The v17 prior update calls the generator on the distinct points. There is no unique way to pass the 64 row labels into that shorter call through our hook. We stopped at that call. Passing a truncated vector or arbitrarily picking one class could silently change the training objective.

The [small reproducer](mixed_check.py) checks the exact number of rows seen by the hook and the overlap of support IDs. The separate fits use only single-label batches and retain the categorical labels on the critic penalty. No dependency internals were changed.

## Reproduce

Use the [pinned environment](../requirements.txt) and run the following from this directory. Each training command recomputes and checks the saved metrics. The CSV reader treats the literal word `null` as a test name.

```sh
python -B -m unittest test_condition test_independent test_contrast
python -B mixed_check.py
python -B balance.py --seed 22
python -B balance.py --seed 251
```

A control that recovers group means has earned a test on donor data. The [follow-up design](INDEPENDENT.md) requires better performance on held-out distributions, differences and drug controls before using a different ranking.
