# Did the ParticleGAN release change the result?

**All 48 saved training runs reproduced exactly.** We trained again on [ParticleGAN 0.19.0](https://pypi.org/project/particlegan/0.19.0/) using the same 12 splits and seeds 22 and 251. This includes 24 joint models and 24 pairs of separately trained models. The [audit table](refit_check.csv) lists old and new file hashes. All 864 fields other than the release record matched in type, shape and bytes. Maximum absolute change in generated profiles was zero at 750, 1,500 and 3,000 updates.

This checks the software change. The same participants, folds, treatment measurements and CellGemma predictions contribute the same evidence as before. Repeated training adds no observations and cannot establish whether a drug helps people.

[We also tested the new default recipe](UPGRADE.md) with the [same two controls](v21_controls.csv). Both separate-model fits recovered a known difference of 2 (2.06 and 2.01) and stayed near zero for identical groups (0.10 and 0.13). The alternating model only recovered 0.27 and 0.20. We ruled it out before the donor check.

## Run the current training comparison

From the repository root, install the [treatment environment](../requirements.txt) with Python 3.11. Use the [training command](../../../scripts/train_particlegan.py) to verify the saved generators without private data or to refit from the PsychAD `psychad-neurons.h5ad` input in `data`. See [study inputs](README.md). Set `--source` to a different folder if needed.

```sh
python -B scripts/train_particlegan.py --verify-only
python -B scripts/train_particlegan.py
python -B scripts/train_particlegan.py --recipe unified_v17
python -B scripts/test_train_particlegan.py
```

The default uses ParticleGAN 0.19.0 with Unified v21. Both training commands use the ALZ network sizes, seeds 22 and 251, and [one label per draw](LABELS.md). They mix both groups in every update. The v17 option checks this same correction with the earlier recipe. The [original v17 replay](RELEASE.md#refit-from-the-studies) uses its own training loop and weights.

Each full run rebuilds the three donor splits, trains six generators from scratch and checks every saved array at 750, 1,500 and 3,000 updates. A mismatch stops the comparison. When the models match, it rechecks the held-out scores against five alternatives and prints the comparison with the measured average. The two seeds can run together or sequentially with `--workers 1`. The command deletes its temporary donor files on exit. It leaves the published data, weights and results unchanged. Exact matches can depend on CPU and package versions.

## What stayed fixed?

We used the [ALZ Unified v17 settings](../formulation.json). Only the package release and wheel digest differ from the [archived formulation](../formulation.source.json). For each run the source training data had to reproduce its previous split hash before fitting. Earlier analyses keep their original software records. The earlier drug rankings and masked-level experiments used 0.18.1.

For exact reproduction of the older experiments use the [0.18.1 snapshot](https://github.com/difflabai/alz-perturb-gan/tree/3ae72b89de2324680a11a571b43c7f817a589a50/research/treatment). Training now verifies 0.19.0. The checksums covering those scripts have changed. [This list](replay_changes.json) records the original and current verification files. Use the audit below to verify that only source hashes, their dependent hashes and one previously stale README checksum changed in those files. Original draws, orders, decisions and failures are retained.

## Check without downloading donor data

Use Python 3.11 and the [treatment environment](../requirements.txt). Run in this directory. The version was checked against PyPI on 19 December 2026. The wheel SHA-256 was `c2e5b72b48c23f96ed63e1dff03a1dbc17fe6a707843c09b1b2050c4cb0727a4`. The common [wheel and model checks](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/MODELS.md) cover all three projects.

```sh
set -e
unset MKL_CBWR
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
CACHE="$(mktemp -d)"
git worktree add --detach "$CACHE/previous" 3ae72b89de2324680a11a571b43c7f817a589a50
OLD="$CACHE/previous/research/treatment"
python -B refit_check.py --baseline "$OLD" "$CACHE" report --installed --check
python -B replay_audit.py "$OLD"
python -B -m unittest test_refit test_upgrade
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

The training command resumes from complete local outputs. It never edits the [old training states](https://github.com/difflabai/alz-perturb-gan/tree/3ae72b89de2324680a11a571b43c7f817a589a50/research/treatment). A new cache forces new fits.
