# The neuron model missed an astrocyte association

**Keep EGFR as a cell-specific question. No inhibitor earns a treatment test here.** In the same 538 people, the difference in EGFR RNA between Alzheimer’s cases and controls was positive in astrocytes in all three held groups. Neurons showed a small difference in the other direction overall. The simple mean of the training donors beat ParticleGAN for predicting the astrocyte difference. A neuronal comparison alone could have obscured this association.

[Question and rules fixed before this comparison](https://github.com/difflabai/alz-perturb-gan/blob/a666111/research/treatment/human_targets/cells/PROTOCOL.md) · [Complete paired estimates](paired.csv) · [Training and test counts](folds.csv)

## One difference within each person

The [PsychAD collection](https://cellxgene.cziscience.com/collections/84ce6837-548d-4a1f-919f-0bc0d9a3952f) supplied 293 cases and 245 controls with both cell types. We dropped two of 540 donors from the neuronal sample and 38 of 576 from the astrocyte sample, preserving the original neuron folds. The [selection record](receipt.json) counts 32,732 neuronal and 34,356 astrocyte profiles in these pairs. Each donor contributes once to each mean. The unit is log1p expression after normalization to 10,000 counts.

| EGFR | Control mean | Case mean | Difference and 95% interval | Age and sex standardized difference |
|---|---:|---:|---:|---:|
| L2/3 neurons | 0.050 | 0.043 | −0.0065 [−0.0153, +0.0021] | +0.0005 |
| Astrocytes | 1.363 | 1.413 | +0.0499 [+0.0041, +0.0980] | +0.0267 |
| Astrocytes minus neurons in each donor | 1.313 | 1.369 | +0.0564 [+0.0116, +0.1029] | +0.0262 |

Intervals are descriptive percentiles from 5,000 paired donor resamples within diagnosis, for the unadjusted differences only. The last column averages differences in overlapping age and sex strata, weighted by their combined sizes. Only 446 donors have overlap. The source assigns 147 people to a broad 80-plus category. We keep that category separate. Using five-year groups for the remaining ages leaves 494 people with a paired difference of +0.0452. Selection, tissue condition, ancestry, comorbidity, cell state and timing of death can affect these results. The design cannot identify a cause, a drug direction or a change during life.

## Does the model add anything?

Both cell types were refitted using [ParticleGAN 0.18.0 and ALZ Unified v17](../../formulation.json) with preprocessing fitted on training donors. The separate fits got the direction of the held astrocyte difference right in all three groups. Mean squared error fell from 0.000507 at 750 updates to 0.000413 at 1,500 and 0.000226 at 3,000. The direct mean gave 0.000034. On the eight risk genes the separate fits gave 0.000385 versus 0.000352 from the direct mean. The neuronal fits also missed the prespecified improvement rule. The folds share training donors.

[Learning curves](scores.csv) · [Held predictions](genes.csv) · [Fold errors](errors.csv) · [Decision](decision.csv)

## Why the distinction matters

The [initial human genetics work](../VINTAGES.md) already suggested astrocytes, so the direction was anticipated. A [second study of regulatory evidence](https://www.nature.com/articles/s44400-025-00049-5) predicted increased EGFR from a different variant and tested regulation in a human microglial line. That result concerns another cell type. Neither study establishes that higher expression hurts people or that an oncology inhibitor would help. The useful next evidence would be a direction-specific improvement in neuronal support under human disease conditions with preserved cells at a tolerable exposure. A fall in RNA alone would not suffice.

## Reproduce

Use the [Census environment](../../current_v17/census-requirements.txt) for the two downloads. Set DATA to an existing private workspace for the public source and keep identifiers there. Use the [treatment environment](../../requirements.txt) for the replay.

```sh
python -B ../../current_v17/census_slice.py "$DATA"
python -B sample.py "$DATA"
```

```sh
python -B paired.py "$DATA"
python -B effects.py "$DATA"
python -B -m unittest test_paired
```

In a separate checkout without the saved fit directories, use `paired.py "$DATA" --train` for new fits, then compare with the published values. The two seeds per split and the two networks per separate fit do not increase the biological sample size.
