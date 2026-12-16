# Did the wider search find a drug to pursue for Alzheimer’s disease?

**Laduviglusib looked promising on average. Most plates missed.** Six of 13 met the gene target at the higher level and five of 15 at the lower level.

Only rucaparib had repeat readings at two levels within a blood estimate. It fell short. We still lack that comparison for the other 1,389 compounds. This search covers compounds outside our two product lists. We cannot assume they are sold today.

[Results by compound](drugs.csv.gz) · [Earlier leads, plate by plate](earlier.csv) · [How to verify this](REPLAY.md)

## What changed?

For laduviglusib the averages passed at both 5 and 2.5 µM. Even the first plate and the remaining plates together passed at both. **Only 11 of 28 plates passed individually.** The two levels also relied on one growth reading. We lack evidence that enough free drug reaches the brain.

Saracatinib missed on all six higher plates and passed on one of eight lower plates. Neither result held up across plates after subtracting the readings from untreated solvent controls. The [earlier study](../other_exposures/README.md) explains the differences between blood measurements and the lab levels.

## How much could we compare?

We looked for two lab concentrations that the estimated peak of free drug in blood could cover. We used the highest such level and the highest one no more than half as large. We counted each compound once per row.

| How far we got | Compounds |
|---|---:|
| Searched beyond the product lists | 1,390 |
| Had a blood estimate | 42 |
| Had a usable gene reading within that estimate | 7 |
| Had two suitably spaced readings | 1 |
| Had at least two separate plates at each level | 1 |
| Met the gene target on average at both levels with repeats | 0 |

Even when we accepted one plate per level, none met the gene target twice. [All blood comparisons](blood.csv) · [Counts including the earlier approval records](counts.csv)

We recovered six extra concentrations, only one with repeats. They did not give another compound a pair within the blood estimates. Of 42 compounds with an estimate, seven had even one usable level within it.

A plate repeats a laboratory measurement. Several plates can come from the same cell line and tell us nothing about how responses vary between people. A useful follow-up would need to show a benefit in working nerve cells at a level that reaches the brain without harming supporting cells. This study did not measure memory or independence.

## Could a missing blood measurement hide a lead?

We tried every pair that **any** blood estimate could select. This tests the effect of missing information. It cannot tell us those levels are attainable.

| What would be possible | Compounds |
|---|---:|
| At least one pair with repeats | 160 |
| Gene target met on both averages, allowing single plates | 4 |
| Gene target met on both averages and every plate, with repeats | 0 |
| Also had cell growth at least 80% of control at both checks | 0 |

Four compounds passed on average at some pair. Only laduviglusib also cleared the growth check. **No compound passed the gene test on every plate at both levels.** We used a separate protein and cell study for [other Alzheimer’s evidence](../repurpose/FOLLOWUP.md). These cells cannot establish a change in memory or independence.

[Pairs that met both averages](signals.csv) · [All possible pairs](windows.csv.gz) · [What the drug names tell us](labels.csv)

## Did the models find repeatable changes?

We had frozen rankings for 93 compounds with an earlier approval record. At 10 µM we could compare the first plate with the remaining plates together for **93**. This asks about a gene change at one high lab concentration. A change on this test can fail at lower concentrations or on individual plates.

All 93 compounds had repeat readings. Six met the older gene rule, but none met the target on the first plate and the remaining plates together. All 33 methods therefore scored zero. Changing the gene reference to ParticleGAN gave a signal for nemonapride under that split, but it missed on individual plates and lacked growth data. The result depends on the reference.

We found no reliable advantage for either ParticleGAN run. We checked all 33 lists of ten without replacing missing results. A small count leaves large uncertainty. [Every method](methods.csv) · [All choices and unknowns](historical.csv) · [Pairwise uncertainty](differences.csv)

[Original plan](PLAN.md) · [Main report](../../../README.md)
