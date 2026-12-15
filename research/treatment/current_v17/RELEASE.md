# Did the ParticleGAN release change the result?

**All 48 saved training runs reproduced exactly.** We trained again on [ParticleGAN 0.18.1](https://pypi.org/project/particlegan/0.18.1/) using the same 12 splits and seeds 22 and 251. This includes 24 joint models and 24 pairs of separately trained models. The [audit table](refit_check.csv) lists old and new file hashes. All 864 fields other than the release record matched in type, shape and bytes. Maximum absolute change in generated profiles was zero at 750, 1,500 and 3,000 updates.

This checks the software change. The same participants, folds, treatment measurements and CellGemma predictions contribute the same evidence as before. Repeated training adds no observations and cannot establish whether a drug helps people.

## What stayed fixed?

We used the [ALZ Unified v17 settings](../formulation.json). Only the package release and wheel digest differ from the [archived formulation](../formulation.source.json). For each run the source training data had to reproduce its previous split hash before fitting. Earlier analyses keep their original software records. The drug ranking and masked-level experiments already used version 0.18.1.

## Check without downloading donor data

Use Python 3.11 and the [treatment environment](../requirements.txt). Run in this directory. The version was checked against PyPI on 15 December 2026. The wheel SHA-256 was `6376c5f4698f4a7979edca83673beae8c64060eb024c1145489747b0e6128385`. The common [wheel and model checks](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/MODELS.md) cover all three projects.

```sh
set -e
unset MKL_CBWR
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
CACHE="$(mktemp -d)"
git worktree add --detach "$CACHE/previous" f21147af2d21846db35dd53a67c98878d3b66461
OLD="$CACHE/previous/research/treatment"
python -B refit_check.py --baseline "$OLD" "$CACHE" report --installed --check
python -B -m unittest test_refit
```

## Refit from the studies

Set `DATA` to the source directory used by the [neuron](README.md), [paired cell](../human_targets/cells/README.md) and [vascular](../vascular/README.md) analyses. Use a fresh private cache outside any checkout. The prepared arrays include individual records. Do not publish them. The replays use a single CPU thread, NumPy 1.26.4 and PyTorch 2.14.1. Exact equality can be hardware dependent. Investigate differences before comparing results.

```sh
python -B refit_inputs.py current_v17 "$DATA" "$CACHE"
python -B refit_inputs.py human_targets/cells "$DATA" "$CACHE"
python -B refit_inputs.py vascular "$DATA" "$CACHE"
python -B refit_check.py --baseline "$OLD" "$CACHE" all
python -B refit_check.py --baseline "$OLD" "$CACHE" report --check
git worktree remove "$CACHE/previous"
```

The training command resumes from complete local outputs. It never edits the [old training states](https://github.com/difflabai/alz-perturb-gan/tree/f21147af2d21846db35dd53a67c98878d3b66461/research/treatment). A new cache forces new fits.
