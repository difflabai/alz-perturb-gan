# Checking the held plate predictions

This is a retrospective evaluation. We recorded the [comparison](https://github.com/difflabai/alz-perturb-gan/commit/f0bdb479055c09aed857efa67f22f3560e442903), [forecasts and selections](https://github.com/difflabai/alz-perturb-gan/commit/37b32bb402da63444c6e772a67dfa0891d8b3f35) and [exploratory checks](https://github.com/difflabai/alz-perturb-gan/commit/f861d302e9556cb8929c7d5103f9a92b90b89d02) in separate commits. Reproduce from this directory in Python 3.11 with the [pinned environment](../repurpose/requirements.txt). Use one CPU thread for the numerical libraries.

## Check the results from the saved forecasts

```sh
set -e
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset MKL_CBWR
sha256sum -c --quiet SHA256SUMS
python -B lock.py --check
python -B assess_repeats.py --check
python -B sensitivity.py --check
python -B -m unittest test_patterns
(cd ../.. && python -B build.py --check && python -B -m unittest test_charts)
```

The lock checks the saved inputs, proposals, projected scores, selected weights, choices and forecasts. Model names beginning with Earlier use the previous approach that can share technical plates between training and evaluation. Exclude them from the new comparisons. The initial order uses the [existing hash](../individual_wells/tables.py), with the highest eligible level selected per drug. The blood panel includes every eligible level when calculating squared error. The two other panels split at 10 µM. Panels may overlap.

## Refit the forecasts from the original archive

Rebuild the public LINCS 2020 matrices once across the three projects. Follow the [listed drug instructions](../individual_wells/REPLAY.md) and [development set instructions](../wider_plates/REPLAY.md). Set MAT and DEV to the respective directories containing instances.npz. Set INFO to the [sample information file](../quality/REPLAY.md) instinfo_beta.txt. Set RP to a writable scratch directory. The code checks archive and matrix hashes, then compares both disease projections to the frozen plate tables. Use the same environment and thread settings as above.

```sh
: "${MAT:?}" "${DEV:?}" "${INFO:?}" "${RP:?}"
python -B labels.py "$INFO" --check
python -B data.py
python -B patterns.py --check
for side in 0 1
do
    for seed in 22 251
    do
        python -B generate.py "$side" "$seed" --check
    done
done
```

Then rerun the first block. Numerical libraries, hardware and compression can affect the last digits or file hashes. Use a fresh checkout when generating files by dropping the check flags. Do not replace earlier frozen outputs to force a match. The search uses [ParticleGAN 0.18.1](https://pypi.org/project/particlegan/0.18.1/) through [our implementation](../repurpose/search.py) and the [ALZ recipe](../formulation.source.json). We repeated all four searches and checked their saved results. One first attempt stopped after a numerical failure. Only the order of the same 24 examples was reversed for retries. The four search JSON files preserve the failures and checkpoints.

## Read the tables

* [Development folds and eligibility](../repeat_value/roster.py) and [plate reconstruction](data.py) preserve drug families and separate plate halves. For each target half, the other half supplies all development inputs and targets. Existing disease axes and plate eligibility are fixed. The cutoffs were defined on these historical data. Even the held comparisons are internal.
* [Patterns](patterns.py) projects out the unpenalized columns before fitting ridge. The tuning loss in [settings](settings.csv) uses the mean of the other plates as the target. This drops a constant shared across penalties. Final [errors](counts.csv) include the omitted within-group variance. Every drug carries weight one, shared among its eligible doses, eligible halves at each dose and all ordered pairs on that half. For different projects we remove all plates from the first project from the possible second readings.
* [Loss](loss.csv.gz) is by drug, [turns](turns.csv.gz) by possible first plate. In [contrasts](contrasts.csv) the gain is baseline error minus method error. Positive favors the method. The paired intervals resample whole chemical families 5,000 times. No interval is estimated for one family. See the [plan](PLAN.md) for the three-study sign tests. The [fixed lists](ranks.csv) use net counts relative to the reference, resampling family contributions without choosing new lists.
* [Order checks](orders.csv) use a shared random plate order, and random eligible half per drug per replay. Each share is a ratio of totals. The range of differences across orders is descriptive. [Label checks](within_by_label.csv) report all accepted records within the blood estimate. The two-level check holds the selected concentrations fixed. The agree field counts positives shared by both gene scores. Clear means the nearby growth screen passed. Labels can denote related preparations, and repeated records do not imply different donors.
