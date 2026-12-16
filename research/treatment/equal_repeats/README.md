# Would repeating the lab tests help with Alzheimer’s disease?

**153 of 183 incomplete comparisons need at least one new drug level.** None has two levels in range. Repeating a test at the same amount would still leave a gap. We found no new candidate for memory or everyday independence.

![Of 183 incomplete comparisons, 146 need two new levels, 7 need a second level, 0 need repeats and 30 need a blood or identity check.](../../../docs/repeat-cost.svg)

[Look up the medicines](https://difflabai.github.io/alz-perturb-gan/#repeat-cost) · [Download the missing tests](medicines.csv) · [Original results](../parent_levels/current.csv)

**Nilutamide and domperidone still need two levels each.** Both have [growth checks in two labs](../outside_growth/README.md). The next decision also depends on whether the active drug reaches the brain. A gene change in developing cells cannot show that someone’s memory will improve.

## How much work is missing?

We counted individual lab plates at 24 hours, including usable samples that were missing from the original combined data. Each medicine needs readings at two amounts that fit our estimate of free drug in blood. The lower amount must be at most half the higher one. Here we asked for two plates per level.

| What’s missing | Medicines |
|---|---:|
| Two new levels | 146 |
| A second level | 7 |
| Repeats at levels already tested | 0 |
| A blood measurement | 16 |
| A positive lower estimate, where we only have a range starting at zero | 12 |
| A check of which form of the drug was tested | 2 |
| Total | **183** |

For penicillin G, one plate out of four met the target. For vandetanib, one out of six did. Neither has a second drug level in range. More repeats of the same level would still leave both gaps.

For the 153 with a usable estimate and verified identity, full coverage would require **at least 598 additional drug readings**. That’s 299 new levels measured twice. One lab plate can carry many readings. We didn’t count controls, failed tests, cell growth or checks in different donors. This is a minimum for coverage, not a proposal to run every test.

## Did anything hold up in range?

Across all 193 medicines, 10 had two suitable levels in individual samples. 10 had repeats at both. In 9 cases we could check both levels on at least two of the same plates. Belinostat met the target on four of nine plates at each of the two selected levels. Only three of the same plates passed at both levels. The higher level raised a growth warning. All nine plates came from one project. [Earlier checks on belinostat](../individual_wells/README.md)

[All individual results](testing.csv) · [Every pair with two hits per level](all_signals.csv) · [How we counted](REPLAY.md)

## How often did a hit repeat?

At a common high concentration of 10 µM, we had between two and 50 plates per drug. We gave each medicine the same weight and tried every way to draw two different plates. When the first plate met the target, the second did so **12% of the time**. The 95% range across chemical families was 4–21%. This high level can exceed the amount in blood.

| Same amount in the same cell type | Medicines | How often a positive repeated |
|---|---:|---:|
| Any two plates | 169 | 12% |
| Any two plates, limiting the list to drugs in more than one project | 39 | 28% |
| Same list, drawing from different projects | 39 | 24% |

Only 3 drugs had a hit in at least two projects. A project code groups experiments in the same archive. It doesn’t establish independent labs or donors. The 95% range for the last row was 0–40%. We can’t tell how much changing projects affected agreement.

For 142 medicines we could hold a third plate aside. When the average gene pattern of the first two passed, the third passed 15% of the time. When both passed separately, the third passed 31% of the time. Both rates depend on which medicines were tested.

## Did ParticleGAN help?

**We wouldn’t change the ranking method.** We trained on 164 other compounds. Each method chose ten medicines from the same 169. The main score averages the weaker reading from two plates. A higher number is better. A double hit means both plates met the target. The expected count averages over every way of choosing two plates per medicine.

Both ParticleGAN runs picked vorinostat and nimodipine, each with at least two positive plates. Vorinostat raised a growth warning. We lacked a growth check for nimodipine. Replacing the generated profiles with measured ones left both sets of ten unchanged.

| How we chose ten | Weaker score | Expected double hits |
|---|---:|---:|
| ParticleGAN, run 1 | −0.0101 | 0.43 |
| ParticleGAN, run 2 | −0.0079 | 0.43 |
| Regression | −0.0078 | 0.40 |
| Model using two other cell types | −0.0009 | 0.91 |

The weaker ParticleGAN result was 0.0092 below the strongest comparison. The 95% range for the difference ran from −0.0336 to −0.0037. A 300-step checkpoint in run 2 had a higher average, but we chose 1,200 steps as the test in advance. Its two double hits both had growth warnings.

The drug readings, training data and comparison scores are historical. We kept the original decision for every medicine. The experiment can compare predictions about gene activity, not effects on people.

[All 50 methods](methods.csv) · [Ten picks per method](picks.csv) · [What repeated](confirmation.csv) · [Plan](PLAN.md) · [Reproduce the checks](REPLAY.md)
