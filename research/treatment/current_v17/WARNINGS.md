# Can we spot a misleading neuron result?

**A simple cell count found 11 warnings in 20 checks. ParticleGAN found four.** We would use counts to flag results needing a second look. The simple count still missed 161 of the 172 low energy readings in the full screen.

![Neuron energy. ParticleGAN found four warnings in 20 checks, the best starting rule six, regression four, the equal average seven and counts from a separate cell study eleven.](../../../docs/cell-warnings.svg)

Lower tau can look promising even when a drug leaves neurons short of energy. In the [five-day neuron screen](../../../paper_watch/drug_screen/PROTOCOL.md), a warning meant the ATP reading fell below −1 on the lab’s standard scale in at least one of two tests at 5 µM. This is a check on a cell experiment. It cannot tell us whether memory or independence improves.

**The count came from a different experiment.** It used images of A549 lung cancer cells at about 3.33 µM after 48 hours. Counts were available for 426 of 1,516 compounds, covering only 50 of the 172 early neuron warnings. All 20 count choices had measured counts. A count cannot substitute for testing neurons.

**What to do next.** Keep neuron energy and independent cell counts in the same comparison. Before advancing any drug, check active brain exposure, cell survival and neuronal function. Ask separately about memory and everyday activity.

[All 20 choices for each rule](warnings/choices.csv) · [All compounds and readings](warnings/outcomes.csv) · [Original screen](../wider_tests/README.md) · [Human neuron data and analysis](../../../paper_watch/drug_screen/PROTOCOL.md)

## What did the extra data buy?

We started with **1,516 compounds from 618 chemical families**. The images added a measurement for **129** compounds with no close RNA measurement. Requiring all three kinds of measurements would leave only **280**. We kept every compound and recorded each gap. A blank tells us that an input is missing.

| Information from a separate experiment | Compounds | With a warning in our test |
|---|---:|---:|
| RNA within a factor of two of the reference level | 1,086 | 133 |
| Cell images from JUMP | 746 | 84 |
| A549 counts at two levels | 426 | 50 |
| All three | 280 | 32 |
| At least one | 1,215 | 145 |
| None | 301 | 27 |

Only full recorded structure matches count. Another 326 records had a unique match on how the atoms connect, but we could not verify the full structure match for JUMP. The same 3D structure, formulation and exposure in two experiments are never guaranteed. [Check each match](warnings/inputs/coverage.csv) · [Count the gaps](warnings/coverage.csv)

## What did ParticleGAN add?

We let [ParticleGAN 0.19.0](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.19.0) propose combinations of 16 scores. They came from chemistry, measured RNA, cell images and [Google’s CellGemma with four different starting profiles](CONTEXT.md). ParticleGAN supplied one of those profiles as well. We kept related compounds together, taught the model with three groups, and asked it to choose five tests in a fourth, unseen group. Each of four groups took its turn. We were looking for **warnings**, so finding more is better. In the shared [score table](../../rounds/2026-12-20-cell-warnings/round.json), “pass” means the model caught a warning.

**Found** counts warnings in 20 choices. **Missed** counts warnings outside those choices. **Ordered correctly** asks how often a warning ranked above a clear reading for a drug from a different family in the same group. A coin flip averages 50%. The 95% ranges come from resampling entire chemical families. They describe a fixed set of predictions in this screen.

| Method | Found | Missed | Ordered correctly | 95% range |
|---|---:|---:|---:|---:|
| ParticleGAN, combined | 4 | 168 | 58.8% | 53.3%–64.2% |
| ParticleGAN, run 1 | 4 | 168 | 53.4% | 47.5%–59.4% |
| ParticleGAN, run 2 | 3 | 169 | 62.3% | 56.8%–67.6% |
| Best starting rule | 6 | 166 | 61.6% | 55.1%–67.6% |
| Average of 24 examples | 2 | 170 | 54.7% | 49.5%–59.9% |
| 24 more random rules | 7 | 165 | 57.9% | 52.7%–63.0% |
| 24 small variations | 6 | 166 | 60.9% | 55.7%–66.0% |
| Regression | 4 | 168 | 57.0% | 50.9%–63.1% |
| Average of 16 inputs | 7 | 165 | 62.3% | 56.4%–68.0% |
| Average of lab inputs | 8 | 164 | 61.4% | 54.3%–68.2% |
| Regression on lab and chemistry | 8 | 164 | 58.2% | 51.5%–64.7% |
| Cell count at 3.33 µM | 11 | 161 | 54.1% | 49.5%–58.6% |
| Availability alone | 3 | 169 | 51.5% | 45.3%–57.3% |
| Shuffled training labels | 2 | 170 | 50.7% | 45.5%–55.7% |

Cell count ranks the lower A549 measurement against the control. It is one of the 16 inputs. The starting rule was the best of 64 random candidates in training. We kept 24 examples, trained for 1,200 updates per run and selected among 24 new proposals using training scores only. The main rule combines the two selected sets of weights. All 24 fits finished across two seeds, four groups and three sizes.

* Of **56** compounds with low energy on **both** early readings, the count found six and ParticleGAN two. Only nine of the 20 count choices had a later measurement. Seven of those nine had a low energy reading again or for the first time. The later subset was selected. We cannot extrapolate its rate to the missing compounds.
* For ordering **all** eligible pairs, the average of 16 inputs got 62.3% right. The combined ParticleGAN result was 58.8%. The count alone got 54.1%, as many compounds lacked a measurement. Finding a few strong warnings and sorting the entire screen are different tasks.
* **Berberine** illustrates the risk of excluding a predicted problem. It was one of ParticleGAN’s warning choices, yet the [earlier tau and energy criteria](../wider_tests/README.md) held on both initial readings and in the later test. This does not show that an active concentration reaches the human brain.
* Removing the eight CellGemma inputs after fixing the weights left five of the same choices and found five warnings. Its apparent role depends on which metric we use.

**How much did training size matter?** With a quarter, half and all of the available training families, the combined score ordered 53.1%, 54.4% and 58.8% of pairs correctly, respectively. Giving each family equal weight within each class produced 58.0% with all the training families. Leaving the biggest family out of scoring gave 58.3%.

These are known historical outcomes. We compared 46,877 pairs, with many uses of each compound. Only 110 families had warnings. This cannot establish performance in a new lab. Late checks on [different definitions](warnings/sensitivity.csv) and [removing inputs after fitting](warnings/removed.csv) are exploratory. Here earlier target means lower tau with preserved ATP twice and later means meeting the same criteria on a later pair.

[All 33 methods and paired differences](warnings/summary.csv) · [Each held group](warnings/folds.csv) · [Predictions](warnings/predictions.csv.gz) · [Weights](warnings/weights.csv) · [All fits](warnings/fits) · [Alternative readings](warnings/alternate_calls.csv)

## Reproduce the comparison

[First plan](https://github.com/difflabai/alz-perturb-gan/commit/a0d95e141be36718ee0fa9f023d59218cda42bbb) · [Four-group amendment and inputs](https://github.com/difflabai/alz-perturb-gan/commit/fd69532719347462186e67109a128dcd6b9cd209) · [Predictions frozen before scoring](https://github.com/difflabai/alz-perturb-gan/commit/42a8d6fbbfbe5c72a2ba845e4f74e00d88199412) · [Complete plan](WARNING_PLAN.md)

The five-group split put 345 neuron compounds from one family in an otherwise empty group. We changed to four before fitting in any disease. Each training row gets its base predictions from other training groups. For a second stage, we convert these out-of-group scores to ranks using the training distribution. A missing score gets the midpoint. The model cannot use an outcome from a held family. The public source files and upstream normalization can share lab batches. Scores measure transfer across drug families in these experiments.

Use Python 3.11, the [treatment requirements](../requirements.txt) and the [COPD source tree](https://github.com/difflabai/copd-perturb-gan/tree/ebc8219e0aaecc598ec771888647b91d9ce4accb/research/treatment) for the common proposal and chemistry code. Set LUNG to the absolute path of that repository. Run in this directory with assertions enabled.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B warning_fit.py --check
python -B warning_eval.py --check
python -B warning_sensitivity.py --check
python -B warning_chart.py --check
python -B -m unittest test_warning_model test_warning_scores
```

For fresh optimization, use `python -B warning_fit.py --check --refit`. To re-extract the images, set IM to the [A549 archive directory](../image_counts/REPLAY.md) including the original archive and JUMP to the directory with the three [JUMP inputs](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/morphology/INPUTS.md). Run `python -B warning_sources.py "$JUMP" --check`. [JUMP Cell Painting](https://broadinstitute.github.io/jump_hub/howto/notebooks/11_retrieve_profiles.html) supplied the profiles. [LINCS Cell Painting](https://github.com/broadinstitute/lincs-cell-painting) supplied the counts. The committed derived data suffice for fitting and evaluation.
