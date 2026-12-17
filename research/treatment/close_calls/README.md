# Can we trust the biggest differences in the Alzheimer’s search?

**Large differences were no more dependable.** The clearest quarter of drug pairs got the order right 48% of the time in a hidden test. Guessing would average 50%.

![At the high level the clearest quarter changed accuracy from 50 to 48% on hidden tests, 52 to 57% on separate repeats and 49 to 45% in another cell type.](../../../docs/close-calls.svg)

The blood and growth check left eight drugs on the hidden tests. We found no comparable pairs with separate repeats there. Keep the direct tests of whether a treatment can protect memory and everyday independence.

[See the 856 comparisons](examples.csv) · [All methods](comparison.csv) · [What we set in advance](PLAN.md) · [Reproduce](REPLAY.md)

## What did we compare?

Which of two drugs moved gene activity further in the direction we wanted? We took separate readings at the same high concentration, 10 µM, after 24 hours. We kept the quarter with the biggest gaps and checked whether the order held up. A drug could score higher than its partner while both missed the gene target.

| Check | Pairs kept | Drugs kept | All pairs | Quarter kept | 95% range |
|---|---:|---:|---:|---:|---:|
| Hidden test | 856 of 3,422 | 141 | 50.1% | 47.8% | 36–59% |
| Separate repeats | 1,606 of 6,421 | 149 | 52.4% | 56.6% | 46–66% |
| Other cell type | 1,064 of 4,254 | 115 | 48.6% | 44.9% | 32–59% |
| Other families | 102 of 408 | 53 | 51.9% | 44.5% | 25–66% |

* **Hidden test.** We knew the two drugs had also been measured together. We hid that result until after making our predictions.
* **Separate repeats.** No shared plate. Each drug had another measurement on a different plate. Four different plates per pair.
* **Another lab.** We compared with the [Ginkgo VCPI study](../borrow_cells/REPLAY.md) at the same time and concentration. The first two checks used immature nerve cells. The other lab used leukemia cells. Each drug gets equal weight. Chance averages 50%.
* **Other families.** We repeated the hidden test on a separate group of medicines with a [history of approval](../borrow_cells/HISTORY.md). Some may no longer be available.

The clearest 856 pairs involved 141 medicines. Only two pairs fit both blood estimates. Neither had adequate growth recorded for both drugs. Counting each pair once, 390 of 856 matched. Some drugs have many more partners than others. We give every drug equal weight in the table. The ranges describe the clearest quarter when we vary the mix of chemical families.

On the extra set of drugs with a history of approval, accuracy for the clearest quarter was 45% across 53 drugs and eight plates. There were no lower-level pairs with separate repeats in the unpaired group. Including more comparisons cannot make an unreliable order into a treatment result.

## Did the models help?

The two ParticleGAN runs got 46% and 53% right on hidden tests. Averaging other cell types reached 64%, below the 70% we required. The other lab used leukemia cells, so it cannot tell us whether the result repeats in immature nerve cells.

| Method | Hidden test | Separate repeats | Other cell type |
|---|---:|---:|---:|
| Separate readings | 47.8% | 56.6% | 44.9% |
| Drug-free adjustment | 45.5% | 56.9% | 45.1% |
| Other cell scores | 63.9% | 52.3% | 54.6% |
| CellGemma | 56.8% | 57.0% | 42.4% |
| Regression | 54.6% | 44.0% | 47.0% |
| ParticleGAN 1 | 45.5% | 55.7% | 45.8% |
| ParticleGAN 2 | 53.4% | 56.7% | 42.6% |

Each method chose its own quarter. On [the same pairs](same_pairs.csv) we can isolate the effect of changing the predicted order. No model consistently beat the simple alternatives by our required margin. None used the second lab’s gene measurements for these predictions.

## What happens at more realistic levels?

We applied the rule again within each group. Blood requires a lab level within the earlier free blood estimate for both drugs. Growth also requires at least 80% growth in nearby tests for both. Each drug pair can occur at several levels.

| Group | Check | Comparisons kept | Drugs | Correct |
|---|---|---:|---:|---:|
| Lower | Hidden test | 72 of 285 | 19 | 57.6% |
| Lower | Separate repeats | None | 0 | — |
| Blood | Hidden test | 12 of 46 | 12 | 36.1% |
| Blood | Separate repeats | 1 of 4 | 2 | 0.0% |
| Blood and growth | Hidden test | 9 of 35 | 8 | 54.2% |
| Blood and growth | Separate repeats | None | 0 | — |

The limited data here do not support filling any treatment gaps.

[All growth checks](growth.csv) · [Missing repeats](eligibility.csv) · [Uncertainty by family and plate](ranges.csv) · [Before filtering](../plate_references/README.md)
