# Can we use another lab to choose nerve cell tests?

**The same two drugs stood out. Neither repeated.** Trazodone and vorinostat came first and second with or without the extra data. Both needed more drug than the earlier blood estimates supported. Neither cleared the repeat check.

![Matches in ten picks without and with extra data. Original test 2 and 2. Repeat check 0 and 0. Other families 0 and 0.](../../../docs/borrow-cells.svg)

[See the drug results](outcomes.csv) · [Compare the methods](MODELS.md) · [What we fixed in advance](PLAN.md) · [Reproduce](REPLAY.md)

## How did we check?

We hid results we already knew. We asked a model to choose ten drugs expected to shift gene activity in the intended direction in immature nerve cells. We then gave it extra data from [another lab](https://perturbseqr.maayanlab.cloud/download) and asked again. The extra lab used leukemia cells, a different kind of cell. We could use its measurements for 117 of 172 drugs.

| Test | Drugs checked | Matched in the full group | Without extra data | With extra data |
| --- | ---: | ---: | ---: | ---: |
| [Original gene test](../repurpose/PROTOCOL.md) | 172 | 18 | 2 of 10 | 2 of 10 |
| [Repeat check](../shared_tests/PLAN.md) | 169 | 2 | 0 of 10 | 0 of 10 |
| [Other drug families](HISTORY.md) | 67 | 4 | 0 of 10 | 0 of 10 |

Each row gives every method the same drugs and ten choices. The repeat check goes back to the original samples. It requires a match on the first plate and again across the remaining plates. The last row uses different drugs with a record of prior approval. Their current availability is uncertain.

## Did this change what to test?

A simpler model using just two other cell types found six original matches. Of its repeat-test choices only belinostat cleared the stricter check. It had a growth warning and failed at a lower level.

We checked another 67 drugs. Only four met the original gene target. Both versions of the model missed all four. None of the 67 passed the repeat check. The lab results do not show which medicines would protect memory or daily skills.

**Nilutamide moved from eighth to seventh. That change in rank doesn’t tell us whether it reaches the brain. The new data used 64 times the higher of the two levels we need.** Nothing here shows a benefit to memory or everyday independence. We still need evidence of an attainable amount in the brain and preserved function in mature nerve cells.

[What still needs measuring](plans.csv) · [Read the Alzheimer’s report](https://difflabai.github.io/alz-perturb-gan/#borrow-cells)
