# Could we use samples the lab rejected?

**No flagged brain cell sample filled a missing comparison. We found just one usable match to check this kind of measurement error.** Only one medicine had a flagged and a usable result to compare. The level was far above its estimated free blood peak.

The lab marked some measurements as unreliable because the counts varied too much. We took every sample with only that flag and asked two questions. Would we find anything new by counting it? Could we at least use it to predict which result would repeat?

## Why there is no brain prediction here

**Lorazepam was the only listed medicine** with both a sample rejected for this specific reason and an accepted plate at the same concentration. The gene score missed its target. At 3.1 µM the concentration was over 300 times our estimate of free drug in blood (0.009 µM). It tells us little about what would happen in a person.

The only development compound with such a comparison was a different molecule. We did not fit a model to one example. We also did not use lung or leukemia cells as replacements for neurons.

Of 183 open questions, 141 [lack two suitable levels](../media_limits/README.md) even without a blood limit. The [second neural study](../neural/README.md) provides some actual observations in a different system. The useful next measurements would test exposed, mature human neurons at lower levels with known brain exposure and assess whether their function is preserved.

## What if we counted them all?

| Search | Already had two levels to inspect | Extra comparisons if we ignore the flag | Met the gene target twice |
|---|---:|---:|---:|
| COPD | 31 | 23 | 0 |
| Osteoporosis | 14 | 3 | 0 |
| Alzheimer’s | 0 | 0 | 0 |

The 45 previous comparisons each lacked a repeat. The extra 26 would require counting a rejected plate as evidence. Pooling all 574 flagged readings in range with usable readings still yielded **zero pairs** over the threshold. The same held with ParticleGAN’s reconstructed disease patterns. Of the 71 pairs only 18 had reassuring growth data at both levels, 3 raised a concern and 50 lacked enough growth data. All 711 original questions stay open.

[Each unresolved comparison](impact.csv) · [Which levels changed](open.csv) · [Every selected pair](pairs.csv) · [Totals](impact_summary.csv)

## Do the flags still help us make a prediction?

**At higher concentrations they carry some information. At levels we might reach in blood we couldn't rely on them.** We used medicines excluded from training and checked the predictions against other lab plates. We compared errors with always predicting the training average. A smaller error is better.

| Method | Lung, all 1,575 levels | Lung, 520 in range | Bone, all 563 levels | Bone, 180 in range |
|---|---:|---:|---:|---:|
| Take the flagged reading as is | 34% worse | 46% worse | 28% worse | 56% worse |
| Combine models without generated inputs | 11% better | 2% better | 18% better | 7% worse |
| Combine all 16 estimates | 11% better | 2% better | 18% better | 7% worse |
| ParticleGAN diagnostic, seed 22 | 6% better | 1% worse | 13% better | Under 1% worse |
| ParticleGAN diagnostic, seed 251 | 6% better | 5% better | 5% better | Under 1% better |

The combined model used gene readings, their quality, chemical structure and CellGemma. Its improvement across all levels was larger than we would expect from sampling different drug families alone. Within range, the uncertainty includes both improvement and worsening. A simple model using only the concentration and technical details did about as well there. These are **relative changes in mean squared error**, not estimates of health benefits.

**ParticleGAN 0.18.1 did not win.** Both full runs stopped with numerical errors. Recomputing the failed operations in higher precision let us finish both runs, separately marked as diagnostics. The better run found one of two above-target lung readings in its ten in-range picks. CellGemma also found that one. Neither method had enough positive observations to establish reliable selection. [What failed and what we changed](REPLAY.md#numerical-check)

[Plan before scoring](https://github.com/difflabai/alz-perturb-gan/blob/682bfd9f5f6d76b00aca2cebc8d2865ec3ccd27a/research/treatment/flagged_samples/PLAN.md) · [Locked lists](https://github.com/difflabai/alz-perturb-gan/tree/422ae27186d44125a25b2f0cf711ed570af63086/research/treatment/flagged_samples) · [All model results](performance.csv) · [Family intervals](intervals.csv.gz) · [Replay](REPLAY.md)
