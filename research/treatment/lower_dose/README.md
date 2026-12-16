# Can we skip the lower test?

**It didn’t help. We could check just 27 of 169 drugs. The shortcut saved zero tests.** Seven drugs stood out in an earlier analysis of these samples. None cleared the cutoff when we went back to individual plates.

We hid a real measurement near 1 µM, about a tenth of the higher concentration. We tested the shortcut on 27 of 169 medicines in neural precursor cells. Each had at least two plates at both levels. These tests measure gene activity after 24 hours. They cannot establish a benefit in people.

![7 drugs passed the earlier method, 0 when combining plate readings and 0 on both parts of the repeat check.](../../../docs/lower-dose.svg)

## What changed when we checked the same samples?

We matched 27 drugs by identity and exact concentration to our [earlier analysis](../levels/README.md). It used a published summary of gene changes. Here we combined gene measurements with one vote per plate, then calculated the score. We also scored the first plate and the rest combined separately. We call that a repeat only if both pass. These are technical checks on related data.

Of 7 above the earlier cutoff, **0** also cleared the new one on the combined reading and **0** passed all three checks. We used the two methods’ own development cutoffs (0.0523 and 0.0500). Both the scoring and the cutoff changed. This comparison was added after looking at the test results. [Match each drug](overlap.csv) · [Earlier rankings on the same drugs](earlier_methods.csv)

The 142 other medicines with a high reading lacked a qualifying repeated reading near 1 µM. The range was too wide to rule any of them out. We need actual measurements in the right cells at relevant concentrations.

## Would we lose a signal?

We tried skipping a test only when the entire prediction range fell below the cutoff. We would have skipped **0 of 27**. We would have missed no signals. With no positive examples, we cannot assess how often this would miss one. The lower concentration’s own cutoff is also 0.05. Neither rule saved a test.

We need more drugs measured at both levels, including some that pass the repeat check. With no repeats, we can’t tell how often the shortcut would miss one. The range covered the combined readings for 27 of 27 medicines and every member of 26 of 26 chemical families. We used the worst error per family in 10 separate calibration families to set a nominal 90% range. Coverage of typical drugs says little about the few that pass.

Among 142 incomplete cases with a high reading and no qualifying repeat test near 1 µM, that level fit 21 lower blood estimates. The shortcut would set aside 0 of them. Those are projections. **Zero gaps were filled.** The blood estimates are earlier estimates for free drug. They do not establish sustained exposure in tissue. [Check every reading and gap](cases.csv) · [Try the other thresholds](screening.csv)

## Did ParticleGAN help?

The simple regression on the higher reading had smaller mean squared error than either full ParticleGAN run. Neither difference excluded zero in the [family resampling check](contrasts.csv). Replacing generated inputs with measurements left both sets of ten picks unchanged. Both seeds completed on the first attempt.

| Model | Mean squared error | Mean absolute error | Combined signals in ten | Repeats in ten |
|---|---:|---:|---:|---:|
| Training mean | 0.001663 | 0.03452 | 0 | 0 |
| Copy high | 0.002222 | 0.03959 | 0 | 0 |
| High regression | 0.001378 | 0.03024 | 0 | 0 |
| Ridge | 0.001762 | 0.03413 | 0 | 0 |
| Extra trees | 0.002093 | 0.03693 | 0 | 0 |
| Dose ParticleGAN | 0.001633 | 0.03444 | 0 | 0 |
| Dose measured substitute | 0.001632 | 0.03441 | 0 | 0 |
| Dose ParticleGAN repeat | 0.001604 | 0.03402 | 0 | 0 |
| Dose measured substitute repeat | 0.001604 | 0.03403 | 0 | 0 |

Smaller error is better. The mean predictor ties every drug, so its ten use the frozen key order. “Retry” uses the same seed with the example order reversed. “Repeat” in a model name denotes seed 251. The first run uses seed 22. These are two searches on one data set.

16 of 27 drugs shared at least one plate between the high and low levels. The correlation in ranks was 0.225 between the combined readings. It was 0.466 comparing the first high plate with separate lower plates (27 drugs), and 0.067 between the first low plate and the remaining low plates. Plate and drug effects can be hard to separate.

[All 61 rankings](performance.csv) · [Learning curves](curve.csv) · [Plate checks](plates.csv) · [Plate IDs](matches.csv) · [Study plan](PLAN.md) · [How to verify](REPLAY.md)
