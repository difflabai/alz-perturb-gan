# Would a different drug database change our shortlist?

**Two picks stayed in the top four. Only one had an encouraging trial result.** Using the first two gene predictions, resveratrol ranked third, second and second. The [longer answers](FULL_DECODER.md) on our front page are a separate test. Nicotinamide ranked first each time and missed the daily skills test. Even a perfectly repeatable first place can be misleading.

![Ranks among 39 drugs. Resveratrol stayed in the top three and galantamine moved from 12th to fifth to third. Lornoxicam fell from second to 38th.](../../../docs/notation.svg)

At higher precision, [each rewrite still changed three of four picks](PRECISION.md) when we used just the first positive gene.

## Which results deserve a closer look?

* **Resveratrol** stayed visible in this test at a fixed concentration. In a [different test using the amount in spinal fluid](RESVERATROL.md), its rank ranged from 14th to 42nd of 52. The [daily skills finding](RECOVERY.md) still needs an independent check of the same formulation, benefits and harms.
* **Galantamine** had the other favorable result in the 39-drug group. The standard text missed it. One rewrite found it. Averaging predictions across all three moved it from 12th to third.
* **Nicotinamide** had no clear daily benefit in [its small trial](https://clinicaltrials.gov/study/NCT03061474?tab=results). The two other original picks, **lornoxicam** and **latrepirdine**, lacked enough usable trial data to grade. Missing evidence cannot count as failure or success.

## How much does the order of the letters matter?

We wrote each molecule three ways, checking the connections between atoms, charges and stereochemistry. The name, concentration and tissue stayed the same. Of 39 drugs, **38 changed rank**. For 34 drugs, including lornoxicam, all three descriptions took the same number of model tokens. Changing lornoxicam alone moved it from second to 36th. Changing all the descriptions at once moved it to 38th.

Google’s CellGemma saw **348 different prompts twice** across 43 unique drugs in two overlapping searches, four tissue inputs and a blank for each input. Identical prompts gave identical results. In the [two-position test](SECOND_GENE.md) 14 of the 39 trial results were unresolved. We already knew which trials looked promising and ran no new patient study.

| Tissue input | Picks shared by all three | Daily skills signals with usual text, A, B | Signals after averaging |
| --- | ---: | ---: | ---: |
| ParticleGAN | 2 | 1, 1, 2 | 2 |
| Measured | 1 | 1, 1, 1 | 1 |
| Compressed | 2 | 1, 1, 2 | 2 |

Averaging any two versions found both signals with ParticleGAN. The compressed input also found both when averaging all three. On a separate list of 15 drugs with other trial outcomes, the model found one favorable trial using any spelling or their average. Only one of those four picks stayed on all three lists. This small retrospective result does not establish that averaging will improve the next search. No change in care follows from it.

## Can we prevent this error?

A database can describe the same molecule starting from a different atom. Before calling CellGemma, [the new input check](notation_normalize.py) converts equivalent descriptions to a fixed form using RDKit 2025.09.6. It requires a separately verified reference and a full matching InChIKey, including stereochemistry. A salt, different charge, changed stereochemistry or unverified structure is not silently substituted. Supply the verified name and concentration separately. Do not use the check to collapse prodrugs, metabolites or distinct products.

We rebuilt all **516** input templates from the three spellings across all four profiles. [Every normalized input matched its original hash](notation/normalized.csv). The original inputs were already standardized. This gives us repeatable comparisons when we import the same drug from different sources. It does not make the model recognize equivalent molecules on its own. An identical prompt is not independent evidence.

## How to check the result

The [plan](NOTATION_PLAN.md), [three versions per molecule](notation/panel.csv) and [frozen orders](https://github.com/difflabai/alz-perturb-gan/blob/40e0a7a3195bbd0737661d65222d2f692799e588/research/treatment/current_v17/notation/order.csv) describe the comparison. The test uses previously graded studies. We never chose a spelling because of its clinical result. [Every change](notation/swaps.csv) · [Individual ranks](notation/ranges.csv) · [All methods](notation/summary.csv) · [Safety flags and missing outcomes](notation/picks.csv) · [Differences allowing for unknowns](notation/paired.csv)

Use the [verified environment](RELEASE.md) and the frozen [CellGemma comparison](SECOND_GENE_PLAN.md). From this directory, run the archive checks with one thread per numerical library.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B notation_panel.py --check
python -B notation_normalize.py --check
python -B notation_infer.py --check
python -B notation_rank.py --check
python -B notation_eval.py --check
python -B -m unittest test_notation
```

To repeat inference, supply the pinned local snapshot as the positional argument to the panel, normalization and inference commands. Add `--wheel "$W"` to the panel and inference commands. Use the [recorded numerical setup](notation/predictions.json) for exact agreement. The 1 µM comparison holds concentration fixed. It says nothing about exposure in patients.
