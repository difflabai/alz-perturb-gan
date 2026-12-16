# Can an early test fill a missing result for Alzheimer’s disease?

**No. The six-hour test missed all eight later signals. Both early signals fell short later.** We kept the [original decisions](../parent_levels/current.csv). These are gene measurements in a lab. This check found no new medicine to pursue.

![Of 60 matching drug levels, 2 met the gene target only at six hours, 0 at both times, 8 only at 24 hours and 50 at neither time.](../../../docs/times.svg)

We matched 60 tests of 60 medicines at six and 24 hours. Each match uses the same drug, amount and cell type. This first count includes levels higher than we’d expect in blood. Some drugs appear at more than one level.

## What fit our blood estimates?

**Only two of the 183 incomplete medicines had a six-hour reading within our blood estimates.** Caffeine and valproic acid each had just one. Neither supplied the missing pair.

| Medicine | What we found within the original estimate |
|---|---|
| Caffeine | At 10 µM the ParticleGAN score was 0.0525, just over 0.05. The direct score was 0.0469. The first plate missed and the rest together passed. At 24 hours both averages went the other way. |
| Valproic acid | At 10 µM neither gene pattern met the target at either time. |

We lacked enough solvent readings for correction at all three levels in range. Even without a drug, 4 of 73 solvent wells exceeded the direct cutoff. In a separate [cell check](../outside_growth/README.md) caffeine also raised a caution about cell counts.

Across all times other than 24 hours, **3 medicines** had at least one reading in range. None had two levels far enough apart at the same time. At six hours, we could match 2 readings in range with a 24-hour result. Neither met the direct target at either time.

[Look up the 3 medicines](https://difflabai.github.io/alz-perturb-gan/#other-times) · [Download the 3 readings](medicines.csv) · [Compare other estimates](available.csv)

**What to do next.** [Nine medicines](../outside_growth/README.md) have growth checks that could help plan the next gene tests. They include domperidone and nilutamide. The early readings did not fill those gaps. We did not measure memory or daily function.

## Could six hours help us choose ten medicines?

**The early measurements did not give ParticleGAN an advantage.** Both new runs picked vorinostat, which raised a growth warning. Run 2 also picked clozapine, for which the growth result was missing. Neither hit held up on the first plate and the remaining plates separately.

| How we chose ten | Later gene hits | Mean score | Hits that repeated on the split |
|---|---:|---:|---:|
| ParticleGAN with early measurements, run 1 | 1 | 0.0039 | 0 |
| ParticleGAN with early measurements, run 2 | 2 | 0.0150 | 0 |
| Regression with early measurements | 2 | 0.0023 | 0 |
| Regression without early measurements | 2 | 0.0040 | 0 |
| Result from another cell type (MCF7) | 4 | 0.0280 | 1 |
| Six-hour result alone | 2 | 0.0100 | 0 |

The strongest comparison used a different cell type. Two of its four hits raised growth warnings and two lacked a growth check. The weaker ParticleGAN run’s average was 0.0240 below the best comparison. In 5,000 resamples of chemical families the 95% interval for that difference ran from −0.0552 to −0.0103. Replacing the generated inputs with measured ones changed zero picks in run 1 and one in run 2.

We scored 56 methods on the same 59 medicines at 10 µM. 8 cleared the direct gene target at 24 hours. The score measures how far the gene pattern moved in the direction we wanted. A large change can also occur when cells are harmed. For the split check we required a hit on one preselected plate and on the other plates taken together. Plates are technical repeats. No new patients or tissue donors entered this comparison.

[All methods](methods.csv) · [Ten choices each](picks.csv) · [Outcomes by medicine](observed.csv) · [How ParticleGAN combined the models](REPLAY.md)

## What else did we check?

All 60 exact matches were at 10 µM. We found no matching lower levels in this panel. A result here says little about what a medicine does at lower amounts in the brain.

At 10 µM, carrying forward the early score gave an average error of 0.0380. Learning a linear adjustment gave 0.0308. A single average from other drugs did slightly better at 0.0304.

The direct score uses the pattern measured in the disease study. We also used a pattern generated with ParticleGAN. Both rely on the same drug measurements. We cannot count them as independent evidence. The generated pattern flagged three readings. It missed all eight later signals.

[All time comparisons](transfer.csv) · [Measurements for each match](matched.csv.gz) · [Solvent and repeat checks](plate_checks.csv) · [Plan](PLAN.md) · [Reproduce or audit](REPLAY.md)
