# What data would change the Alzheimer’s disease search?

**A second gene measurement is the biggest gap.** For 139 of 183 incomplete medicines, only one level passed the original quality checks. No new drug passed. No test here measures memory or everyday independence.

![183 incomplete medicines. Every eligible pair missed a check for 38. One usable level for 139. A gene result above the blood estimate for 4. Check identity for 2.](../../../docs/missing-tests.svg)

[Find the 38 medicines](https://difflabai.github.io/alz-perturb-gan/#need-new) · [One usable level](https://difflabai.github.io/alz-perturb-gan/#one-level) · [Model comparisons](MODELS.md) · [All 183 gaps](gaps.csv)

## Which experiment would help?

**Nilutamide would inform 230 comparisons.** Ten lists chose nilutamide and 23 didn’t. That gives 10 × 23 = 230 comparisons. CellGemma picked it with both the measured and the generated cell profiles. Both final ParticleGAN lists left it out. Two labs checked cell health near both proposed levels. Adding cimetidine takes coverage to 322 comparisons. Domperidone adds 15 more. We still need both gene readings.

**Sorafenib could settle 3 comparisons.** The first ParticleGAN list and the average of its starting examples have nine drugs in common. Vorinostat already fell short. Sorafenib is the other choice. The only gene test was far above our blood estimate. We need to verify free drug exposure in the brain and would need new gene and growth readings.

The first question counts how many lists disagree about including one drug. The second asks where it is the last unknown difference. We held the earlier misses fixed. These are ways to prioritize measurements, not evidence a medicine works.

We compared each of the 33 top-ten lists with each other list once. Of 528 comparisons, 521 have at least one unknown difference. 10 medicines on the lists have [a growth test we could use](options.csv) at two proposed levels. Testing all 10 would inform **450 comparisons and settle none**. Every one still has other unknowns. The lists, including repeat runs, often overlap. They are not independent votes.

## Could a different blood study be enough?

We let the estimated amount of free drug in blood vary from zero to beyond every lab level. Each time, we took the highest measured level that fit and the nearest one at half that level or below. Both needed a large enough gene change and adequate cell growth. We kept the same cells, time and rules. This deliberately includes unrealistic limits.

| Why the original comparison is incomplete | Medicines |
|---|---:|
| Every possible pair missed the gene target at least once | 38 |
| A pair met the gene target but raised a growth warning, with no better pair | 0 |
| Only one usable level | 139 |
| A pair met the gene target only above the blood estimate | 4 |
| The drug identity needs checking | 2 |
| Total | **183** |

The first two rows give **38**. They stay incomplete. Another lab level can change the answer. Only **fluoxetine, haloperidol, risperidone and tretinoin** could reach the gene target twice with a different estimate. The closest, tretinoin, needed about 24 times our highest estimate. All four lacked growth data for those pairs, and none held up in the individual samples. A separate test counted fewer immature neurons near both levels of a proposed lower pair for tretinoin.

The individual samples did not supply a pair for any of the **139** single-level medicines. The biggest need is measurements in relevant cells at lower levels. A hit in developing nerve cells would still need to carry over to mature cells. These samples overlap the published averages. They add no donors.

**If we reopen earlier misses too**, another 3 medicines have at least one pair with enough gene change and no recorded growth warning. Some lack growth data. Decitabine and pazopanib could change at higher limits. Neither result held up in the individual samples. Lamotrigine lacks growth results for the alternative pairs.

[Exact pairs, estimates and individual samples](possible.csv) · [Other blood studies](../source_check/README.md) · [Earlier estimates](../media_limits/review.csv) · [Other growth tests](../growth_panels/README.md)

## How much turns on a single test?

| Ways to recheck the 38 | Still short at every possible limit |
|---|---:|
| Both the measured and ParticleGAN disease patterns give this answer | 36 |
| Allow any two levels at least twofold apart, even skipping a miss | 35 |
| Each possible pair includes a missed gene target measured on at least two plates | 38 |
| Also require two plates for both levels and no shared growth reading | 25 |
| Also check individual plates, solvent controls, alternative pairs and both disease patterns | **15** |

These are sensitivity checks. Sparse readings can fail the stricter evidence requirements even when the observed scores are identical. Blood concentrations are only a guide to exposure in tissue. Growth in other cells cannot establish safety.

[Earlier results](../parent_levels/current.csv) · [Both labs](../outside_growth/README.md) · [Smallest sets to compare](closest.csv) · [Methods and checks](REPLAY.md)
