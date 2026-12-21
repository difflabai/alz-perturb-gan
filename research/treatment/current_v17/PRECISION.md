# Did rounding change the Alzheimer’s shortlist?

**Running the same calculation at higher precision didn’t make it trustworthy.** Rewriting the same drug molecules replaced three of the four picks in this test. With more precise arithmetic each rewrite still replaced three. We would keep the [trial comparisons](OUTSIDE.md) ahead of this ranking.

We kept the ParticleGAN tissue profile, CellGemma weights, drug, concentration and units fixed. We isolated the first gene predicted after a plus sign. This step happens before we ask about any later genes. It gives us a way to tell where the ranking starts to change. It cannot tell us whether a treatment works.

## How large was the change?

The distance is the amount of probability that would have to move between genes to make two predictions agree. Zero means identical distributions. One means no overlap.

| What changed? | Typical distance |
|---|---:|
| Run the same text alone, with the original precision | 0.015 |
| Keep it alone, increase precision | 0.024 |
| Rewrite the chemical structure, original calculation | 0.490 |
| Rewrite the structure, original precision run alone | 0.484 |
| Rewrite the structure, higher precision | 0.480 |
| Use different drugs, higher precision | 0.676 |

There were **39 drugs and three distinct descriptions per drug**, giving 117 pairs of descriptions of the same drug and no exact duplicates. Even when token counts matched (107 pairs), the median change was 0.505 at higher precision. The ten remaining pairs differed by up to three tokens and gave 0.423. A change in text need not change its length to matter.

One example shows why this matters. In this first-gene test, galantamine ranked **sixth** in the original run and **fourth** after processing the same input alone. At higher precision it placed **fourth, ninth and eleventh** under the three descriptions. Scyllitol was the only pick common to all three at higher precision. These are separate from the [two-gene study](NOTATION.md) and [longer answers](FULL_DECODER.md). No outcome was used to choose the encoding.

We set a [minimum improvement](https://github.com/difflabai/alz-perturb-gan/commit/5fc9beb16d9ab02f4575b16b2d602ce1da9327ba) before these runs. The median change within the same drug had to fall by at least half, the ratio to the difference between drugs had to fall, and fewer selections had to change. **The first requirement failed.** This rules out extra calculation precision as a sufficient fix. It leaves open the effects of how the checkpoint was trained, the prompt and our scoring method.

## What we verified

* We replayed all 130 inputs, including four medicines outside the 39-drug analysis at the original precision (BF16). The original four paths were plus and minus signs with and without a preceding space. The positive path matched the archived probabilities exactly. We compared it with the same path alone, then compared that single pass with 32-bit calculation and TF32 disabled. We cast the same learned parameters. This cannot restore information lost before the checkpoint was released. Each 32-bit calculation gave exactly the same answer twice.
* We preserved the original uncached one-position computation. To fit the model we kept one embedding table on the CPU, gathered only the selected rows and copied those back. We checked the original precision before and after this change for the blank and first drug in each tissue. We also recorded how much probability fell on the tissue panel before normalizing it. The panel does not cover every possible token.
* Distance is half the sum of absolute differences. The within-drug numbers are medians. Between drugs, we averaged over descriptions using the same format, then over distinct drug pairs so each drug contributed equally. These summaries describe sensitivity, not an estimate of clinical accuracy. We also subtracted the matched blank, compared the change with the disease profile by cosine similarity and used the original scoring direction. A shared blank has no effect on the distances in the table. Changing the blank can change the scores.

[Prompt record](precision/vectors.csv) · [Batch replay](precision/batch.csv) · [Controls](precision/controls.csv) · [Summary](precision/summary.csv) · [Each pair](precision/distances.csv) · [Scores](precision/scores.csv) · [Picks](precision/choices.csv)

## Reproduction

Use the Python 3.11 [release environment](RELEASE.md) and the settings from [the original test](NOTATION.md). These commands use the saved probability vectors and require no fresh model download.

```bash
export PYTHONPATH=..:../trial_effects
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B precision_infer.py --check
python -B precision_batch.py --check
python -B precision_eval.py --check
python -B -m unittest test_precision
```

To repeat inference, use the same [checkpoint](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76) at `MODEL`, the 0.19.1 wheel at `WHEEL` and the [recorded runtime](precision/precision.json) on an RTX A6000. Exact checks can depend on the hardware.

```bash
python -B precision_infer.py "$MODEL" --wheel "$WHEEL" --check
python -B precision_batch.py "$MODEL" --wheel "$WHEEL" --check
```

[First predictions](https://github.com/difflabai/alz-perturb-gan/commit/278a37bcce983f181bdbecc80b7e5ace9ca01844) · [Paired analysis](https://github.com/difflabai/alz-perturb-gan/commit/5d2f954292706d7040ae3439cb68ff6eb3430d12)
