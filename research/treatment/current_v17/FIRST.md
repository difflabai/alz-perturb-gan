# Can a first neuron test tell us which compounds to measure again?

**ParticleGAN found 10 second-test hits in 20 picks. A simple model picked 11.** Six compounds passed all four available readings. None had a verified match to the tested exposure in the brain.

![In 20 retests, ParticleGAN found ten hits, the simple model eleven and ParticleGAN without the first reading two.](../../../docs/first-reading.svg)

**A first measurement helped more than adding another model.** ParticleGAN picked ten second-test hits in 20. All ten passed the first test too. The simple regression picked 11, including two that missed the first test. The direct rule picked nine. Removing the first measurement left two hits. Of the 20 learned picks, two had low ATP in the second reading, four were above our free blood estimate and 16 had no matched product in the earlier table.

## What survived two more readings?

The [follow-up table](first/confirmation.csv) covers **80 matched compounds**, selected for favorable tau readings in both screens. Applying our locked rankings to just those 80, ParticleGAN picked six of ten that passed both later readings. So did the best starting rule. The first score and simple regression each picked five. A random ten would average 3.13. This enriched subset cannot tell us the success rate in new compounds.

Of 25 later successes, **six also passed both original readings**. Five were in the main 20 ParticleGAN choices. Fluvastatin was the exception.

| Among those six | What held the decision back |
| --- | --- |
| Fluvastatin | [A different amyloid test](../../../paper_watch/drug_screen/amyloid/README.md) missed the required Aβ42 decrease. |
| Atorvastatin | The 5 µM test was far above the earlier estimate of free drug in blood. |
| Berberine | A [separate screen of human neurons](../../../paper_watch/drug_screen/README.md) reported cell damage at 0.5 and 5 µM. |
| Nifuroxazide | It missed the [separate gene and amyloid checks](../mir132/README.md). |
| Paclitaxel and antimycin A | We lack a matching brain exposure and an independent demonstration of preserved neuronal function. |

[All later picks](first/followup_picks.csv.gz) · [Method comparison](first/followup.csv) · [Independent neuron records](first/neuron.csv)

The independent lists covered just 119 of 1,516 parents. Among the 25 later successes, eight had a damage flag, two appeared only with other observations and 15 had no record. Absence cannot establish safety. The next evidence that could change our decision would be preserved neuronal function at a credible free brain exposure in other donor lines. We cannot infer preserved memory or independence from these readings.

## Can a model tell us which twenty to check?

The [original screen](https://www.cell.com/article/S1934590918306039/pdf#page=1) tested compounds at 5 µM for five days. Each reading includes phosphorylated tau relative to total tau and a measure of cell energy (ATP). Our hit requires tau Z below −2 and ATP Z at least −1 in the same reading. We ranked by the smaller margin to those cutoffs. These are repeat measurements in a single donor line.

We used 1,516 compounds from 618 chemical families. Of those compounds, 52 met the first threshold and 38 met the second. 13 met both. Each rule chose five compounds in each of four groups. The chart counts the second result regardless of the first. The primary comparison has a known outcome for every compound. We already knew earlier results on this panel when we designed the study.

| Method | Found in 20 |
| --- | ---: |
| Random choices, expected | 0.50 |
| First reading alone | 9 |
| Simple regression using first information | 11 |
| ParticleGAN | 10 |
| Starting winner | 10 |
| Random mixtures | 10 |
| Small changes to starting mixtures | 10 |
| Always use the ParticleGAN proposal | 9 |
| ParticleGAN without the first information | 2 |
| ParticleGAN without the generated profile | 10 |
| ParticleGAN without CellGemma | 10 |
| ParticleGAN with only first information | 10 |

ParticleGAN found 2, 4, 1 and 3 in the four groups. Of its 20 picks, 18 matched the first score, 14 matched the simple regression and 19 matched the starting rule. When we swapped the replicates, ParticleGAN found 8 of 52 in 20. The reverse test shares observations with the original.

### Does more data help?

With a quarter, half and all training families, ParticleGAN got 8, 10 and 10 in 20. It put a hit ahead of a miss 84.9%, 84.4% and 84.6% of the time in comparisons within each group across different families. Mean within-group rank correlation with the continuous result was 0.23. The simple regression rose from ten hits with a quarter of the families to eleven with all of them. Removing the generated projection did not cost a hit. All 64 runs finished.

On the full training splits the 95% range for correct ordering was 76.2–91.2%. Against the first score the difference ranged from −3.25 to +0.42 percentage points and the gain in 20 ranged from −2 to +3 hits. We resampled whole chemical families within group 10,000 times, keeping scores fixed and choosing five again. Repeated copies count toward the budget. These ranges omit variation from refitting and cannot measure uncertainty across patients.

### What did ParticleGAN learn?

The [paired comparison](PAIRED.md) tried to anticipate both measurements. We now give the first reading of each held compound to every rule that uses it. No other compound from that family can enter training. Inputs trained using later outcomes are estimated for training rows by withholding a whole group, then fit again on all training data to predict the test group. We checked that changing the hidden second outcomes leaves the entire input table unchanged.

* The simple model uses logistic regression on tau, ATP and their smaller margin to the cutoffs, clipped to ±6. The first six inputs include direct readings, this regression and estimates from nearby first results. The other ten come from chemistry, images, gene measurements, two cell counts and four CellGemma estimates. One of these uses the ParticleGAN-generated profile. The [exact definitions](FIRST_PLAN.md) distinguish observed values from model scores. Removing that profile keeps the generator that learns weights.
* We ranked 64 mixtures of these 16 inputs on training pairs. ParticleGAN 0.19.0 Unified v21 trained on the best 24 for 1,200 steps and proposed 24 new mixtures for each seed. A proposal beat the best starter in 2 of eight full-data fits. We kept the better weights and averaged across seeds 22 and 251. The two seeds found 10 and 10 in 20 separately. Ties follow the full structure key.
* To credit a gain we required two extra hits, both seeds ahead and the lower bound for ordering above zero. We required this against the first reading and simple regression for practical value, then against the starter, random mixtures and local search for search credit. [Neither standard was met](first/decision.json). The whole experiment is about predicting the tau and ATP result.

[All observations](first/observations.csv.gz) · [All picks](first/selected.csv.gz) · [Results and intervals](first/summary.csv) · [Each group](first/groups.csv) · [Weights](first/weights.csv) · [Training record](first/training.csv)

## Reproduce the check

20 December 2026 · [Study design](https://github.com/difflabai/alz-perturb-gan/commit/2a46f6e2102b840718d9def7ea3c8c76866a6756) · [Input records](https://github.com/difflabai/alz-perturb-gan/commit/fd6142a342c847f865c47476139c650ed6e9cb9c) · [Rankings before scoring](https://github.com/difflabai/alz-perturb-gan/commit/4c7cfb2ced7bc4ed9971131017473e370acd9f52) · [Measured results](https://github.com/difflabai/alz-perturb-gan/commit/1555e14b4c1fa4fb01b13c1aaeca9240cec41504)

Use the [same environment](WARNINGS.md) as the earlier study. Set LUNG, BONE and NEURON to the COPD, osteoporosis and Alzheimer’s checkouts, respectively, and PG to [ParticleGAN v0.19.0](https://github.com/HyperGAN/ParticleGAN/tree/v0.19.0). Run in this folder. Add `--refit` to the fit command to verify the stored proposals by training again. The last two commands also compare the archived inputs with the original [Table S1](https://ars.els-cdn.com/content/image/1-s2.0-S1934590918306039-mmc2.xlsx) and [Table S3](https://ars.els-cdn.com/content/image/1-s2.0-S1934590918306039-mmc3.xlsx) workbooks. Set S1 and S3 to the downloaded files.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=..:../trial_effects
python -B first_fit.py --check
python -B first_eval.py --check
python -B first_chart.py --check
python -B -m unittest test_first

python -B first_read.py --table "$S1" --check
python -B first_neuron.py "$S3" --check
```
