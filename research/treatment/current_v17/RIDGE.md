# Did fixing ParticleGAN change which compounds we would test?

**All 20 choices stayed the same with the full training set.** ParticleGAN 0.19.1 finished the interrupted searches. It found 11 passes. A random forest trained on joint success found 12. We would keep that simpler comparison in the next test. **No new treatment emerged.**

Nine choices still have unclear interference checks. These readings do not establish preserved memory or daily function. Of 15 matches to an earlier list or phase 4 record, INCA-6 reached the final 20 with an unresolved reading. Neither of the two passes, nifedipine and daunorubicin, reached it. [Review the compounds and experiments](ITERATION.md) · [See outcomes in people](EVERYDAY.md)

## Did the release help with less data?

We held out entire chemical families. Each method chose five compounds per group across four groups. Each cell below shows **passes / unclear results** out of 20. All remaining choices missed. Training size refers to the fraction of training families used. The compounds being scored stayed the same.

| Training data | Original search | Released fix | Earlier switch to higher precision | Simpler rule |
| --- | ---: | ---: | ---: | ---: |
| Quarter | 9 / 7 | 9 / 7 | 9 / 7 | 3 / 11 |
| Half | 8 / 10 | 8 / 10 | 8 / 10 | 7 / 11 |
| All | 11 / 9 | 11 / 9 | 11 / 9 | 12 / 7 |
| Shuffled training labels | — | 4 / 9 | 4 / 9 | — |

All five positions in each of four groups stayed the same at every training size, even with the early switch. No score changed in the shuffled comparison either. Precision did affect some proposals along the way. [Every changed choice](ridge/changed_picks.csv) · [Changes to the entire ranking](ridge/changes.csv)

The released method and the simpler rule shared 6 of 20 choices with all training families. The difference in passes was **−1**. A 95% interval from 10,000 chemical family resamples ran from −6 to 5. Allowing every unknown to count against us gives −5, and counting unknowns in our favor gives 5. We did not establish an improvement. The comparisons reuse the [original observations](ITERATION_PLAN.md). No results here can promote a method to treatment use.

## What the fix actually did

We reproduced one interrupted fit with the [upstream fix](https://github.com/HyperGAN/ParticleGAN/pull/760) on the [published wheel](RELEASE.md). The released library repeats a failed matrix calculation with more precision. On the original problem cases, we saw 1 automatic retries. In 2 other calculations, adding 0.001 to stabilize a matrix left at least one diagonal entry unchanged but the calculation completed. The largest absolute difference in the log determinant on completed single-precision calls was 1.239. These [original failure replays](ridge/previous.csv) reuse inputs from the main experiment, so their counts must stay separate.

Our extra check switched to higher precision whenever that small addition disappeared. We kept the [training settings](../formulation.active.json), 24 examples, 16 mixture weights, two seeds, four rounds and 1,200 updates per fit fixed. This earlier switch is a diagnostic, separate from the release.

| Released search | Fits | Calls to that calculation | Retried | Rounded away without retry | Picks retained by the earlier switch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quarter | 32 | 0 | 0 | 0 | 20 of 20 |
| Half | 32 | 5 | 1 | 4 | 20 of 20 |
| All | 32 | 0 | 0 | 0 | 20 of 20 |
| Shuffled | 32 | 8 | 0 | 8 | 20 of 20 |

Across 128 ordinary fits, the code used that calculation 13 times out of 153,600 updates. At full size all **38,400** updates on real labels followed ParticleGAN’s alternate path for inputs that lack independent variation. The 16 weights sum to one, which constrains them to at most 15 independent directions. The precision issue cannot explain the full-size result. A separate search tests [four directions learned from training scores](DIRECTIONS_PLAN.md).

We matched the earlier local fix on every saved proposal at updates 0, 300, 750 and 1,200, and all 972 held-out scores at each training size. We also refit **48 archived models including the human cell and vascular studies** using the ALZ Unified v17 settings on 0.19.1. All 864 fitted fields matched at the recorded checkpoints. We preserved the original release labels on the archived files. [Refit comparison](active_refits.csv) · [Current tissue models](active_models.csv)

<details><summary>Reproduce this check</summary>

[Plan](RIDGE_PLAN.md) · [Extension](RIDGE_EXTRA.md) · [Predictions locked before grading](https://github.com/difflabai/alz-perturb-gan/commit/7786269d7702be93ba693ad75b05681c17a308f5) · [All fits](ridge/fits.csv.gz) · [All score comparisons](ridge/orders.csv.gz) · [Required comparisons](ridge/tests.csv) · [Checks on known drugs](ridge/registered.csv) · [Decision](ridge/decision.json)

Use the three project roots in [the replay guide](RECHECK_REPLAY.md) and the [0.19.1 environment](../requirements.txt). From this folder, set `WHEEL` to the downloaded 0.19.1 wheel. The following verifies the archived results without new training.

```sh
export PYTHONPATH=..:../trial_effects
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0
python -B active_release.py "$WHEEL"
python -B active_v17.py --report --check
python -B ridge_rank.py --check
python -B ridge_eval.py --check
python -B -m unittest test_active test_settings test_ridge
```

To train the proposal models again, use the same CPU environment. Run the following in addition to the checks above.

```sh
python -B ridge_train.py "$WHEEL" ridge/draws failure --check
for run in ordinary sensitive extra-ordinary extra-sensitive
do
    for fold in 0 1 2 3
    do
        python -B ridge_train.py "$WHEEL" ridge/draws "$run" "$fold" --check || exit 1
    done
done
```

To retrain the archival v17 models, use a private cache and the corresponding source for each group in [refit_inputs.py](refit_inputs.py). Run `python -B active_v17.py --cache "$CACHE" --prepare "$GROUP" "$SOURCE"` once per group (`current_v17`, `human_targets/cells`, `vascular`). Run `python -B active_v17.py --cache "$CACHE" --shard 0 1`, then `python -B active_v17.py --cache "$CACHE" --report --check`. The offline report check alone verifies the saved comparisons without repeating these fits.

</details>
