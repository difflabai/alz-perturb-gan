# Recheck the hidden pairs

[Plan before fitting](https://github.com/difflabai/alz-perturb-gan/blob/b5b601551d2596e67a52ebb8fb08a9d0c67e5d2c/research/treatment/plate_references/PLAN.md) · [Fixed sources and predictions](https://github.com/difflabai/alz-perturb-gan/blob/82f462f49d3bbed46daeee825260081055be385e/research/treatment/plate_references/lock.json) · [Report](README.md)

This is a retrospective attempt to recover a **relative order** from existing drug data. We knew earlier aggregate findings. No drug selection, hit yield, clinical claim or change of cutoff follows from this exercise.

## Reproduce

Run here on CPU with Python 3.11 and [the pinned environment](../repurpose/requirements.txt). NumPy, pandas and SciPy suffice for the saved proposals. The full run uses [ParticleGAN 0.18.1](https://pypi.org/project/particlegan/0.18.1/) and the [verified ALZ v17 formulation](../repurpose/release.py). Hashes in the lock cover compressed files. Use the committed copies when checking the lock. Replays compare decompressed bytes to allow for gzip header differences.

~~~sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
unset MKL_CBWR
sha256sum -c --quiet SHA256SUMS
python3 -B layout.py --check
python3 -B inputs.py --check
python3 -B freeze.py --check
python3 -B judge.py --check
python3 -B summary.py --check
python3 -B -m unittest test_plates
# Also reproduce the real ParticleGAN training with the complete environment
python3 -B fit.py 22 --check
python3 -B fit.py 251 --check
~~~

## What is hidden?

* [Plate layout](layout.py) uses the [quality-passing lab wells](../quality/README.md), [drug identity checks](../available_peaks/material.csv), [parent estimates](../parent_levels/current.csv), [development panel](../wider_plates/README.md) and [earlier scores](../borrow_cells/REPLAY.md). Their source and reuse terms apply, including the Ginkgo VCPI ReFRAME [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) drug data behind the extra-lab forecasts. No additional patients or donors. Identity conflicts exclude that drug level. A material hold in the blood review excludes that drug.
* [Coverage](coverage.csv) counts unordered different-family pairs by fold and exact dose. Use the first common plate by fixed hash across matching cell variants, then require the two sources to match its exact variant. The first qualifying combination has different plates with at least four controls each, connected after removing the target. Prefer a plate exclusive to the left drug first, then the right. IDs in ascending order define left and right. Give each pair at most one entry per dose. [Unpaired](unpaired.csv.gz) means no common plate at that dose. The same two drugs may meet elsewhere. A single bridge is enough for coverage. We never fill an outcome.
* [Inputs](inputs.py) removes the whole target plate from the reference graph for each comparison. Measurements can reappear as sources for **other pairs**. Only development drug comparisons have labels during fitting. The six forecasts are the original [out-of-fold and reserved inputs](../borrow_cells/features_100.csv.gz). Those forecasts were trained on historical measurements that can share physical plates with the reserved drugs. The target drugs’ own withheld observations do not enter their forecasts. This tests a hidden contrast, not generalization to an unseen lab.
* Offsets come from subtracting each reference mean and solving for the plate shifts with unit ridge penalty. The direct-only correction falls back to zero shift if there is no common reference. Growth follows [the previous rule](../individual_wells/tables.py) within a factor of two of the test level. The blood limit is the earlier lower estimate for free parent. These are coarse comparisons and do not show active drug in tissue.
* [New search](fit.py) uses the first three development folds to obtain examples, then one to select four rules and the last to choose one. [Rules](rules.csv) use tanh of ten times each difference. Unit ridge fits all five development folds with total weight equal to contributing drugs. [Selections](selected_22.csv) and [repeat](selected_251.csv), [curves](history_22.csv) and [repeat curves](history_251.csv), [first log](attempts_22.json) and [second log](attempts_251.json). Both searches finished in the planned order. On the first selection fold the 24 final proposals produced two distinct orders in the first run and one in the second. Small differences in learned weights rarely changed the actual comparison.
* [Scoring](judge.py) joins the locked signs to the hidden margins by zero-based row of [pairs](pairs.csv.gz). Ties earn half. The mean gives equal weight to partners within dose, doses within drug, then drugs. Each reweighting uses 2,000 draws of independent unit exponential weights per cluster, seed 1712. Multiply the fixed equal-drug pair contributions by both family weights, or by the target plate weight, and renormalize in each draw. We added an all-plate sensitivity after the lock that gives every pair the product of its three plate weights. This also stresses dependence from source reuse. Report the middle 95% separately, with the comparator maximum recomputed within each draw. These descriptive ranges do not adjust for multiple checks or account for training uncertainty.
* The decision uses the two-point gain and both prespecified axes on the original target. The adjusted target, position restrictions, small panels and extra stress tests give context. See [all margins](hidden.csv.gz), [prediction signs](predictions.csv.gz), [scores](agreement.csv) and [ranges](ranges.csv). The summary converts fractions to percentages. Every grade applies to agreement on this one lab task.
