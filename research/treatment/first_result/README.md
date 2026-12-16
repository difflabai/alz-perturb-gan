# Can we answer more questions with fewer tests for Alzheimer’s disease?

**Earlier lab counts.** [See the updated blood measurements and lab decisions](../exposure_gaps/README.md).

**Yes, when the two levels are fixed in advance.** Both must change gene activity enough. If the first misses, the second cannot make that pair pass. A missing measurement by itself tells us nothing.

**7 of 7 incomplete comparisons** already missed the gene target at the higher level. Adding only a lower reading cannot rescue those pairs. All 7 still count as incomplete. A repeat or different levels could give another answer.

All seven still need a fair pair. None is among the 34 with a plan supported by two growth readings. For those 34, the missing evidence starts with gene activity in neural precursor cells. Neither growth nor a blood estimate shows that a drug reaches the brain.

[See the 7 partial results](partial.csv) · [Look up a medicine](https://difflabai.github.io/alz-perturb-gan/#medicines) · [See the planned comparisons](stages.csv)

## What if we had stopped after one result?

We replayed 10 comparisons with both readings. **9 would have needed only one** if we had checked the lower level first. Checking the higher level first would have saved 8. We would have reached the same decision about each pair. The ParticleGAN disease pattern gave the same counts.

Every one of these 10 comparisons eventually fell short. This makes stopping early especially effective here. We cannot promise the same savings for a new set of drugs. We would still need both gene readings and growth results for any success.

4 of the 7 partial results have two blood estimates. In 3, the same higher reading missed across the range. For the other 1, the estimates change which levels we can use. The shortcut should not decide those cases without settling exposure first.

## Did a model pick the better level to test first?

7 pairs from 6 chemical families had predictions for **both** levels before the hidden results were compared. Each method could choose which reading to request first. We counted a saving only when the measured first reading missed the gene target.

| Which level first? | Second readings saved out of 7 |
|---|---:|
| Always lower | 7 |
| Always higher | 5 |
| ParticleGAN 0.18.1 | 6 |
| CellGemma drug, measured or generated profile | 6 each |
| Linear combination of predictions (ridge regression) | 7 |

Both ParticleGAN runs saved six readings. Only two pairs had different gene results at the two levels. Seven matched pairs are too few to judge how the methods will compare on new drugs. Across all three projects, ParticleGAN and lower first each saved **151 of 162** second readings. Ridge regression saved 156. These counts describe different projects, with some medicines in more than one. No method supplied missing evidence.

[All methods and uncertainty](order.csv) · [Each decision](choices.csv) · [Historical pairs](pairs.csv)

## Where would new evidence help compare the models?

Of the 34 [possible follow-ups](../common_levels/README.md), **10** appeared in at least one of the 33 original top tens. All 10 need two new gene levels. Only nilotinib appeared on either ParticleGAN list, in the repeat. Among all 34 plans, riluzole needs lower levels under a second blood estimate. [Its patient study](../clinical_overlap/README.md) did not settle whether it helps people stay independent.

To compare the first ParticleGAN list with chemical neighbors we can cancel 2 shared medicines. With the unknowns, ParticleGAN could finish anywhere from **8 fewer to 7 more** successes in ten selections. We cannot tell which list is better for the full lab check. [The original one-level question](../repurpose/README.md) has different results.

[All differences between lists](bounds.csv) · [Which drugs distinguish them](slots.csv) · [Rules and inputs saved before the replay](https://github.com/difflabai/alz-perturb-gan/commit/7d9e642cc4a8ad9e9bec1ea60854c26abb25033c) · [How to check this](REPLAY.md)
