# Could drug binding explain the missing Alzheimer’s results?

**18 of 18 possible additional comparisons still miss the gene target.** ParticleGAN flagged cabozantinib and tivozanib under generous assumptions. Neither met the original gene target twice at those levels. We found no new reason to try a drug in people.

We compared what was added to the dish with the peak amount of free drug in blood. Some of the drug in the dish may have bound to proteins. We asked what would change if cells actually saw less drug. **These are hypothetical comparisons.** We kept all [193 reported decisions](../exposure_gaps/current.csv) unchanged.

## What would help with the 183 open comparisons?

| First problem to solve | Medicines |
|---|---:|
| Need more lab readings at any blood level | 141 |
| Have two readings but no blood measurement | 0 |
| Need lower lab readings even if we use total drug in blood | 24 |
| Some existing blood estimates already cover two readings | 0 |
| Allowing for binding could bring two readings into range | 18 |
| **Still open** | **183** |

We assume the drug is at least as available in the dish as it is in blood. That can be wrong. We also checked every possible cutoff without that assumption. Among the 18 comparisons in the last group, 18 have at least one possible pair with usable samples from two or more plates at both levels. These repeat samples do not add people.

[Find a medicine](https://difflabai.github.io/alz-perturb-gan/#medicines) · [Results for every medicine](limits.csv) · [Methods and checks](REPLAY.md)

## What did ParticleGAN flag?

It identified **two possible pairs** under generous assumptions. We would have to move at least 62% of the way from the free to the total blood level for tivozanib and almost 70% for cabozantinib. In both cases the higher reading missed the original gene target. For cabozantinib the two gene readings also used the same growth measurement. We don’t know whether either drug reached these levels in brain tissue. [See the three cases](review.csv)

**Pazopanib was already assessed and fell short.** A higher pair would clear both checks under either model. At each level, just one of three individual profiles met the gene target. A [separate lab study](../neural/README.md) also changed the answer when a repeat was removed. The result is too fragile to change the decision.

We also found a units problem worth guarding against. In [one source workbook](https://doi.org/10.1093/database/baae063), plasma row 1851 records 0.0106 for pazopanib. The [original study](https://pubmed.ncbi.nlm.nih.gov/26572909/) reports **0.0106%** free. That is 0.000106 as a fraction. Reading the workbook number as a fraction would overestimate free drug by 100 times. This row was not used in our blood screen or the medium comparison. With the original study’s fraction and the screen’s total peak, free drug would be about 0.014 µM. To cover even the higher reading of the favorable pair at 3.33 µM, at most 0.43% could have been free in the dish. We have no such measurement.

Even with no blood limit, none of the 183 open comparisons clears both checks under the original selection rule. More useful evidence would show what reaches brain cells and whether they keep functioning at those levels. These tests did not measure memory or independence.

## Can we predict what was free in the dish?

**We do not have a reliable substitute for measuring it.** In 35 comparisons for 13 medicines, the observed fraction was lower in the dish than in blood five times. The simple binding estimate missed by a typical factor of 1.76. Using other drugs tested in the same medium did slightly better at 1.62. Neither can establish the missing measurements for these experiments.

[Measured values and predictions](errors.csv) · [Model comparison](benchmark.csv) · [Analysis plan](PLAN.md) · [What to measure next](../exposure_gaps/README.md)
