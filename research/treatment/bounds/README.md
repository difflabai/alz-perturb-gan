# What would help most in the Alzheimer’s search?

**Earlier comparison.** See the [updated counts and blood studies](../clinical_levels/README.md) for the latest results.

**We resolved 2 more comparisons. Both fell short.** The main constraint is where the lab measurements were taken. Many tests used more drug than we expect to find in blood.

[Look up 193 medicines](https://difflabai.github.io/alz-perturb-gan/#medicines) · [Every result and reason](current.csv) · [Which readings are missing?](opportunities.csv)

## The two comparisons we recovered

**Azacitidine and belinostat** both fell short on gene activity in neural progenitor cells. We reused the blood measurements from the osteoporosis review for the same azacitidine parent. Even the human estimate that produced an encouraging bone result did not produce one here. We never transferred the effect on bone cells to the brain.

Across the 147 medicines whose lowest gene reading was above the estimated blood peak, the middle ratio was about **109 times** the estimated peak. Finding slightly different blood values is unlikely to fix most of this gap.

**How much did the model help?** With the ParticleGAN pattern, tivozanib and cabozantinib could meet the two checks at some higher concentrations. Their estimated blood levels were too low. We still lack evidence of enough drug reaching the brain, preserved neuron function and a benefit to memory or everyday activity.

**What matters next.** Pair any change in amyloid with living neuron counts and brain-relevant exposure. The [separate neuron study](../extended/README.md) illustrates why. Topiramate lowered the amyloid reading, but the cell count fell below our target.

## Why 183 medicines are still unresolved

| What we have | Medicines |
|---|---:|
| All gene tests above the blood estimate | 147 |
| One gene reading within range | 7 |
| Two readings too close together | 0 |
| A range of blood estimates without a reliable pair | 0 |
| No usable blood estimate | 29 |
| **Total** | **183** |

**We tried every possible blood level** for the 29 without a usable estimate. None could produce a passing pair with the measurements we have. This tells us where to spend time. Another blood reference alone cannot fix the problem for these medicines. A new gene measurement or a study closer to what happens in the body could change the answer.

For 154 of the 183, we have a specific estimate to use for planning. We checked every way one new level could change the comparison, even giving that new reading the best possible outcome. No single new reading would be enough to produce a passing pair.

We then looked for separate growth tests already in the archive. **34 medicines** have enough growth data for a plausible comparison if we can obtain the missing gene readings. Each needs two new gene readings. Select **Growth data for follow-up** in the [lookup](https://difflabai.github.io/alz-perturb-gan/#medicines) to see them. This filter shows which questions cost fewer measurements to answer. It does not predict a benefit.

**Can readings from other cells help?** Only six medicines had enough data to check whether other cells could predict the result in neural progenitor cells. None gave us a positive case to test. [See how we checked](../paired_cells/README.md)

## Where the 2 additional comparisons came from

| Source | New comparisons |
|---|---:|
| [Separating related chemical forms](identity.csv) | 0 |
| [Human exposure records for specific products](products.csv) | 1 |
| [Clinical reports for the same active ingredient](clinical.csv) | 1 |

For each drug, we took the highest tested level within the estimated free blood peak and the highest level no more than half as high. We kept the first reference when two disagreed. [All scenarios](ranges.csv) include the other estimates. We also repeated the calculation using the disease pattern from ParticleGAN 0.18.1. Every active scenario gave the same pass, miss or missing result. The models share the measured drug responses and do not create more independent evidence.

The cell studies cannot establish patient benefit, safety or drug levels in the brain. These are research comparisons. We did not change any model rank or fill in a missing score.

[Study rules](PROTOCOL.md) · [Audit trail and sources](REPLAY.md) · [Previous comparison](../extended/README.md) · [Earlier test of model predictions](../levels/README.md)
