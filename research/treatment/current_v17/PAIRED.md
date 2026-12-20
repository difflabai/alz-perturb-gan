# Why did 80% accuracy in pairs produce no hits in the first 20?

**The paired model missed all 13 drugs that lowered the tau ratio while keeping cell energy above our cutoff.** It got 80% of pairs right. The closest match ranked 11th in its group, and we had only five places per group.

![ParticleGAN E22 ordered 80% of tau and ATP pairs correctly, but found none of the 13 matches in its top 20. The simpler model found one.](../../../docs/paired-models.svg)

The 13 positive results came from 11 families among 1,516 compounds. A typical pair asks whether the model puts one of these drugs above an ordinary miss. The lab decision is harder. A drug has to beat almost everyone in its group to earn one of the five places. **Six of the 20 chosen drugs had a low energy reading.** Nineteen lacked a product match and one was tested above our free blood estimate. Random selection would average 0.17 matches.

The model got 79.7% of 4,182 different-family pairs right (95% range 71.0–87.0%). Without CellGemma it got 80.8% and found one match. The simple starting model got 78.6% and found one. The difference in order between the paired and starting models ranged from −7.3 to +8.3 percentage points. Using a quarter, half and all of the training families raised accuracy from 47.5% to 67.3% to 79.7%. **Every one of those shortlists missed all 13.**

Berberine was the only match any full-data method picked. [An independent neuron screen flagged cell damage at both tested levels](../../../paper_watch/drug_screen/README.md). One smaller training run also picked atorvastatin, above the exposure estimate. Neither finding justifies a treatment claim.

[Tau and energy results](paired/signals_summary.csv) · [Picks, both readings and exposure](paired/signals_result.csv.gz) · [Breakdown by group](paired/signals_groups.csv)

**Next test.** Test whether one real tau and cell energy reading can identify drugs likely to repeat. A change in these markers alone cannot show that a drug preserves memory.

## Can it flag a problem before we get excited?

Our first question was whether 20 lab checks could catch unusually low readings. The lower ATP Z score and higher phospho-tau to total tau ratio Z score across repeats at 5 µM in the same donor line. Flag an ATP score below −1. Also test a ratio below −2 with ATP at least −1. These assays cannot determine memory benefit. We counted a compound once even if it gave two warnings. A low value deserves investigation. It cannot by itself establish toxicity.

| What we measured | Result |
| --- | ---: |
| Compounds from 618 families | 1,516 |
| Warnings from 110 families | 172 |
| Eligible pairs with exactly one warning | 46,877 |
| Correctly ordered by paired ParticleGAN | 59.6% (53.8–65.2%) |
| Warnings expected from 20 random choices | 2.27 |
| Warnings found in 20 by paired ParticleGAN | **6** |
| Same test without the generated disease profile inputs | 9 |
| Without any CellGemma inputs | 5 |
| Starting model alone | 6 |
| Direct training to minimize squared error | 7 |
| [Earlier ParticleGAN search](CONTROLLERS.md) | 7 |

With a quarter, half and all of the training families, warning accuracy was 52.0% → 58.5% → 59.6%. Warnings in 20 went 2 → 5 → 6. The two individual full-data runs ordered 60.7%, 57.9% of pairs correctly. The paired model’s change in order relative to its starting model ranged from −3.5 to +1.3 percentage points. At 100 updates it found seven energy warnings and one tau match. We kept the planned 400 updates for the comparison.

The separate list of 20 drugs predicted to cause low energy included 16 without a matched product and four tested above the estimated free blood level. A product lookup can miss variants and does not measure what reaches the brain.

## What we learned about ParticleGAN

Both the [earlier search](CONTROLLER_PLAN.md) and this test use the same 16 input scores, including CellGemma predictions from the ParticleGAN 0.19.0 Unified v21 profile. The earlier model proposed weights. This time we used the release’s [paired example](https://github.com/HyperGAN/ParticleGAN/blob/v0.19.0/examples/e22_routed_paired.py) to learn a correction to a simple linear prediction of **both lab readings for the same drug**. We also trained directly on prediction error using the same model size and budget. A separate model started without the linear predictions. We left entire chemical families out, used other training families to check proposed changes and used only fitting rows for the initial model. The comparison labelled “Ridge with guard” also fits those extra families.

* **Does the fitting code work on a known answer?** On 128 unseen artificial inputs it reduced error to 8.2% and 8.5% of the zero baseline. Shuffling the target rows gave about 110% and 112%. All 64 paired runs reported gradients on all 16 particles at every update and 1,078 total accepted moves. The 24 squared-error runs bring this to 88 fits. They add no independent biological measurements.
* **How close were the two lab predictions?** The model’s root mean squared error was 0.582. Predicting the middle of the training ranks scored 0.578. Lower is better. These units are percentiles rescaled to [−1, 1]. A good order need not give accurate lab values.
* **Can we credit the new step?** No. The comparison needed a reliable improvement in order and two additional warnings in 20. The 95% ranges use 10,000 resamples of whole families within each held group, with predictions fixed. We compare different families in the same group and give ties half credit. The pairs share drugs. The intervals omit fitting uncertainty. We already knew the earlier results and used these data to develop the methods. A new assay would have to confirm a gain.

## Check the numbers

20 December 2026 · [Rules before fitting](https://github.com/difflabai/alz-perturb-gan/blob/d0f5c457d1ab9a0e8e178b31cbb134279d6b375d/research/treatment/current_v17/PAIRED_PLAN.md) · [Predictions before scoring](https://github.com/difflabai/alz-perturb-gan/tree/13df50b2e97393868262b4aa988f9c5a4361cca2/research/treatment/current_v17/paired) · [Warning scores](paired/warnings_summary.csv) · [20 choices per method and exposure checks](paired/warnings_result.csv.gz) · [Group counts](paired/warnings_groups.csv) · [Decision](paired/warnings_decision.json) · [Paired errors](paired/errors.csv) · [Training](paired/training.csv) · [Known answer and shuffle](paired/synthetic.json)

Use the [warning study setup](WARNINGS.md) here and point PG at the [ParticleGAN v0.19.0 checkout](https://github.com/HyperGAN/ParticleGAN/tree/v0.19.0). The package and example file are checked separately. The second command reads the saved fits. Add `--refit` to verify all 88 by training again.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=..:../trial_effects
python -B paired_check.py --check
python -B paired_fit.py --check
python -B paired_eval.py --check
python -B paired_chart.py --check
python -B -m unittest test_paired
```
