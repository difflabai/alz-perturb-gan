# What did the extra measurements change for Alzheimer’s?

**We could check two more medicines. Both fell short on gene activity.** No medicine passed both checks. These results do not support a new treatment.

[Look up all 193 medicines](https://difflabai.github.io/alz-perturb-gan/#medicines) · [Results with reasons](current.csv) · [How to reproduce this](REPLAY.md)

This is the earlier comparison. [See which missing results we later resolved.](../bounds/README.md)

## We removed a requirement that was getting in the way

Our original model needed a measurement at one fixed drug level (10 µM). Some experiments had tested lower levels only. We went back to the original archive and kept the same rules for drug identity, cells, timing and quality. That brought in **21 more listed medicines** without guessing any missing results.

| What we found in the 21 additions | Medicines |
|---|---:|
| Two levels in range, gene change fell short | 2 |
| Only one level in range | 0 |
| No level in range | 15 |
| No estimate of the free drug level in blood | 4 |

We use the highest tested level up to the estimated peak in blood, then the highest at most half that level. A drug needs to move gene activity far enough at both levels and keep cell growth at least 80% of untreated growth. We stop at the first failed check. Missing growth data cannot turn a failed gene check into a pass. A missing reading by itself leaves the question open.

## Why we set both medicines aside

We found enough data for two new comparisons. For both, the two eligible levels were 3.1 and 6.3 µM. We also linked the exact compounds to a [separate human neuron study](https://pubmed.ncbi.nlm.nih.gov/29166618/). We wanted less amyloid without losing cells.

| Medicine | Gene target at 3.1 and 6.3 µM | Amyloid Aβ42 | Neuron count |
|---|---|---:|---:|
| Lamotrigine | Yes, then no | 91.1% | 78.4% |
| Topiramate | No at either level | 78.7% | 83.5% |
| Our targets | Both levels | At most 80% | At least 90% |

Percentages compare treated and untreated cells. The neuron study used 2 µM and one donor. Both drugs met the additional requirement that the Aβ42 to Aβ40 ratio did not rise. **Topiramate lowered the amyloid reading, but fewer cells remained.** Neither result establishes memory benefit. We do not know whether the relevant free drug levels reach brain tissue.

**Lamotrigine** crossed the gene target on average at 0.8, 1.6 and 3.1 µM. Only 3 of 5, 1 of 5 and 2 of 5 individual profiles cleared it, respectively. At 6.3 µM none of five did. Both the measured and ParticleGAN versions missed at that level. We had no matched growth data in the original test.

We found [neuron measurements](neurons.csv) for 119 of 193 medicines, including 10 additions. None of the 10 met all three neuron criteria. The only overall match, [trifluoperazine](../repurpose/README.md), did not clear the original drug screen. These separate measurements cannot replace missing concentrations in the original cells.

**Most useful missing evidence.** We need measurements at lower levels in functioning human neurons, with the number of surviving cells measured alongside any change in amyloid. Preserving memory and everyday independence would require evidence in people.

## Where the gap remains

Across all 193 listed medicines, 136 have no reading in the estimated range and 7 lack a second reading far enough apart. 42 lack a usable peak in the two reference databases. Even if the blood estimate were known, **none of the 4 additions without one** has an existing pair that could pass the gene check. See [all possible blood ranges](windows.csv).

## Did the models change the answer?

We compared the same measured drug effects with the original disease pattern and a [ParticleGAN 0.18.1 reconstruction](../repurpose/contrasts.csv.gz). Four individual readings met the gene and growth requirements. Three also met them with ParticleGAN. None of those four came from the added medicines. The reconstruction uses the same underlying study. It adds no independent donors.

The [earlier model comparison](../levels/README.md) tested whether ParticleGAN could combine other measurements, chemistry and CellGemma representations to recover hidden results. We left the 172 original ranks and model tests unchanged. The added medicines have no rank.

## Beyond listed products

We kept all **1,583 structures** with eligible measurements, including 96 with an approval history in the catalog but no product match and 1,294 other compounds. Among these two groups, 1 had a qualifying pair with an exposure estimate. It fell short on gene activity. A research compound is not evidence of availability.

The [product matches](products.csv) use ingredient names and documented aliases in the US and Canada. They do not guarantee supply, approval for this use or delivery to the relevant tissue. A full chemical match links measurements across datasets. Different salts, routes and formulations may change exposure.

## Check the numbers

We [saved the plan and eligible records](https://github.com/difflabai/alz-perturb-gan/tree/50eaa2e430e7ea4d14fe5bf2f83e79a39263e2f1/research/treatment/extended) before scoring the added profiles. We used 5,851 [profiles](signatures.csv.gz) at 2,618 distinct drug and concentration combinations in NPC. We [set aside 493 records](excluded.csv.gz) without an unambiguous parent match. We reproduced 473 previously scored combinations, including research compounds. The later [cross-checks](FOLLOWUP.md) are exploratory.

- [Enrollment and exposure sources](enrolled.csv) · [Two levels and both estimates](results.csv) · [Counts](summary.json)
- [Individual scores](single.csv.gz) · [Scores at each level](concentrations.csv.gz) · [Other reference patterns](signals.csv.gz)
- [All 40 listed readings in range](in_range.csv) out of 410 measured combinations for listed medicines. We keep repeated records and shared growth measurements separate from biological sample counts.

## What did we find beyond the product lists?

Saracatinib and laduviglusib had conflicting repeat results. Neither establishes a benefit in memory or daily life. [Review all 2 compounds](../other_exposures/README.md)
