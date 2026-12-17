# Can other cells fill in missing nerve cell tests?

**We found matching tests in other cells for 61 of 183 gaps. We still need the brain cell results.** We could check the shortcut on only 17 drugs. None passed the gene test.

[Back to the search](https://difflabai.github.io/alz-perturb-gan/#matched-cells) · [Every medicine](gaps.csv) · [What we hid](outcomes.csv) · [All 52 rankings](results.csv)

![Of 17 medicines, 0 passed the gene test, 6 had distinct growth readings with no warning, and none met both conditions.](../../../docs/matched-cells.svg)

Each row asks a separate question about the same 17 medicines. Six had two distinct growth readings without a nearby warning. Only two of those pairs also fit the blood estimate.

## Which medicines are worth another test?

Only imatinib had exact matches in other cells for both levels in our 16 plans. None of 11 lines cleared the gene test across repeats. The result in neural precursors remains unknown. An estimate in blood cannot tell us how much active drug reaches the brain. Look for preservation of nerve cell structure and function before judging effects on memory or daily independence.

## Could we borrow a missing result?

We found the same medicine at **two exact levels** in at least three other cell lines for **61 of 183 missing comparisons**, using the earlier blood limits. Across 442 medicine and cell line pairs, no line cleared the gene threshold on every reading. This does not settle any missing result in neural precursor cells. The controls below show why.

Only imatinib had exact matches for both levels in the 16 plans, in 11 lines. Thalidomide had nearby matches in nine. No line passed the gene threshold across all repeats. The matches within the blood estimates include five medicines that could affect the earlier comparison of lists. They are raltegravir, penicillin G, cimetidine, thalidomide and trazodone.

## What happened when we hid known results?

We picked two lower levels by the availability of repeats. They could be above the blood estimate. 4 of 17 pairs fit that estimate. Each method picked ten drugs from the same 17 in 16 chemical families. **Right direction** means all four readings moved the way we hoped. **Gene hits** also had to exceed the size fixed in advance. The last column measures how well the full ranking matched the hidden results, from −1 for opposite order to +1 for the same order.

| How we picked ten | Right direction | Gene hits | Hits within blood estimate | Rank correlation |
|---|---:|---:|---:|---:|
| Middle reading across lines | 0 | 0 | 0 | −0.26 |
| Fit to saved scores | 0 | 0 | 0 | −0.31 |
| Fit to new readings | 0 | 0 | 0 | 0.33 |
| Fit to both | 0 | 0 | 0 | −0.07 |
| ParticleGAN, run 1 | 0 | 0 | 0 | −0.34 |
| ParticleGAN, run 2 | 0 | 0 | 0 | −0.04 |
| CellGemma drug description | 0 | 0 | 0 | 0.58 |
| Linked networks with generated cells | 0 | 0 | 0 | −0.13 |

The strongest of the three CellGemma-only rankings used the drug description. It ranked the 17 results with a correlation of 0.58 (95% interval 0.08 to 0.79). We looked at 52 rankings, and ten picks cover most of this small set. Neither ParticleGAN run improved on this. With no hits, even a perfect ordering would give us no positive examples to compare.

Even the strongest minimum, −0.004 for belinostat, was below zero. The cutoff was +0.050. Every method had zero hits. A model that always predicts a miss would do just as well.

We also tried using the middle result from other cell lines to call each drug directly. It predicted zero hits and there were no hits to find. After removing source projects that also tested the target cells, only **2** comparable drugs remained. That leaves too few to score a ranking. The smaller set also contains different drugs. We can’t attribute the change to shared experiments alone.

## How did we recover growth comparisons?

One nearby test can be the closest to **both** gene concentrations. We caught this while reviewing the results. We checked all drugs again with the [same two-reading rule used for planning](../growth_panels/REPLAY.md). We kept the gene results, choices and original screen unchanged.

| Counting drugs with growth readings at two levels | Drugs |
|---|---:|
| Looked clear with the nearest readings | 16 |
| Remove uses of a single reading twice | −15 |
| Remove drugs with a nearby warning | 0 |
| Recover with two distinct readings and no warning | +5 |
| **Usable growth comparisons** | **6** |
| Of these, supported by at least two screens | 0 |
| Of the 6, within the earlier blood estimate | 2 |

These are growth comparisons in laboratory cell lines. The readings can be close to the tested levels without matching them exactly. They cannot establish tolerable exposure or safety in people.

[Growth matches](growth.csv.gz) · [Nearby warnings](warnings.csv.gz) · [Paired differences](paired.csv) · [Overlap across projects](support.csv) · [Frozen rules](PLAN.md) · [Reproduce this check](REPLAY.md)
