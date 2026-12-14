# Does recovering the neuronal contrast improve treatment selection?

**No. Keep the empirical reference and the functional controls.** A pair of [separate class fits](CONTROL.md) recovered the case–control gap much better than our alternating batches. Yet the longer CellGemma analysis put a prespecified neurite injury example first. None of the 15 exposures qualified at either length. See the [fixed criteria](INDEPENDENT.md).

## Held-out participants

Using the identical 540 donors, splits and training-only feature selection, each of six model pairs reconstructed 102–118% of the training gap. Within-fold seed agreement rose to 0.945–0.975. The final gap error fell relative to the alternating batches in all three held folds. Direct estimates won all three on both measures. No person appears in both the training and evaluation sample of a fit.

| Method | Total updates | Energy score ↓ | Error in group difference ↓ | Cosine ↑ |
| --- | ---: | ---: | ---: | ---: |
| Pooled | — | 1.897 | 1.030 | Undefined |
| Empirical | — | 1.869 | 0.345 | 0.944 |
| Alternating | 3,000 | 1.924 | 1.021 | 0.289 |
| Separate | 750 | 1.983 | 0.464 | 0.918 |
| Separate | 1,500 | 1.943 | 0.464 | 0.915 |
| Separate | 3,000 | 1.937 | 0.443 | 0.918 |

[Agreement](independent_agreement.csv) · [Learning](independent_learning.csv) · [Held-fold checks](independent_tests.csv) · [Individual runs](independent_diagnostics.csv)

## Controls correctly ordered out of 12

Each of three favorable examples was compared against four injury examples across the same nine matched forecasts. The comparison is exploratory because the original scores and reference outcomes were known. Only the two-seed projection changed. The replay checks the direct scores, empirical scores, identities, and all token counts.

| CellGemma limit | Direct | Empirical | Alternating | Separate |
| --- | ---: | ---: | ---: | ---: |
| 320 | 6 | 8 | 6 | 8 |
| 8,192 | 7 | 6 | 8 | 6 |

[Nifuroxazide at 5 µM](independent_decision.csv) led at the short limit. [Atorvastatin at 20.2 nM](independent_long_decision.csv) led at the long limit, above all three favorable examples, but cleared both blanks in only four of nine comparisons. That concentration was the [fitted neurite-length threshold](../../../paper_watch/drug_screen/neuronal_tolerance/README.md) in a separate human neuron culture. It does not establish toxicity in a patient. This ordering would be a poor basis for allocating a functional experiment. [Short controls](independent_guardrails.csv) · [Long controls](independent_long_guardrails.csv)

## Replay

Use the [same data as the first model](README.md#replay). The first command verifies the training signatures and regenerates final support predictions from saved parameters for both classes, each fold and both seeds. The second reuses both locked CellGemma runs. The files are deterministic within the [research environment](../requirements.txt).

```sh
python -B independent.py /path/to/data
python -B independent_drugs.py
```

To train from scratch, use a fresh directory without the `independent/*.npz` files and add `--train` to the first command.
