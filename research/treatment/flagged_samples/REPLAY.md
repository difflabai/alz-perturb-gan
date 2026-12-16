# Reproduce the flagged measurement test

The [study plan](PLAN.md), [fitted estimates](METHODS.md) and [precision amendment](PRECISION.md) precede the comparison. Scores for usable plates were already public in the preceding [individual study](../individual_wells/README.md). The earlier plates were excluded from model inputs. Use the same raw sources and drug identities as that study. The [frozen files](freeze.json) contain hashes for all concentrations and selections, including the 1,656 levels with a flagged plate but no usable match in the two modeled panels. These unmatched predictions cannot be scored.

## Local audit

Use Python 3.11, NumPy 1.26.4, pandas 1.5.3, SciPy 1.16.0 and scikit-learn 1.4.2. With the tracked data, run from this folder in any project.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset MKL_CBWR
sha256sum -c INPUTS.sha256
sha256sum -c TRAINING.sha256
python -B lock_lists.py --check
python -B validate.py --check
python -B impact_flags.py --check
python -B -m unittest test_flags
python -B ../../build.py --check
python -B ../../test_charts.py
```

## Raw data and model fits

First rebuild the [archived individual measurements](../individual_wells/REPLAY.md) in OLD and locate the [chemical arrays and CellGemma states](../growth_transfer/REPLAY.md). Set LUNG, BONE and NEURON to the three repository roots. Set LINCS and BRIDGE as in those guides. Use the same Python environment with RDKit 2025.09.6, h5py 3.15.1, PyTorch 2.14.1+cu130 on CPU and [ParticleGAN 0.18.1](https://pypi.org/project/particlegan/0.18.1/). We used one thread and MKL compatibility mode only for the preference runs. Numerical results may differ across machines.

```sh
set -e
export LUNG BONE NEURON LINCS BRIDGE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset MKL_CBWR
cd "$LUNG/research/treatment/flagged_samples"
NEW=$(mktemp -d)
python -B collect.py "$NEW" "$OLD" --metadata "$LINCS/instinfo_beta.txt"
python -B measure.py "$OLD" "$NEW" --check
python -B train_repeat.py "$NEW" --check
export MKL_CBWR=COMPATIBLE
python -B propose_mixes.py --check
python -B precision.py --check
python -B old_growth.py --check
unset MKL_CBWR
python -B lock_lists.py --collect --check
python -B held.py "$OLD" "$NEW" --check
python -B validate.py --check
python -B impact_flags.py --collect --check
```

The collector reuses 5,520 passing solvent samples and adds 4,794 individual treatment samples from the same pinned [LINCS archive](https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/level4/level4_beta_trt_cp_n1805898x12328.gctx). It checks original sample IDs, full parent keys, measurements, archives and the 978 genes. Among otherwise eligible samples with only the `count_cv` failure we discarded one ibrutinib observation that shared an RNA plate with a passing sample at the same concentration. An absent failure reason on a failed sample never qualifies. No flat profile remained.

* [Input plates](plates.csv.gz) and [level features](flagged.csv.gz) precede access to [reserved measurements](reference.csv). The average profiles use wells within RNA plates, then plates within concentration. A solvent correction subtracts the mean of at least four usable wells from that plate. When unavailable it uses the unadjusted profile and an explicit indicator. [Input quality](collect.py) is recorded without replacing the source flag.
* The [family splits](folds.csv) cover development and held drugs separately. The [training outcome](development.csv) is continuous. `available` is used only to define whether a target can be scored. Neither this count nor a passing sample enters the [prediction features](train_repeat.py). [Archived weights](weights_100.csv) and [held predictions](predictions_100.csv.gz) include baselines, replays without generated inputs, a separate generated disease direction, ParticleGAN proposals and diagnostic results. Ties are settled by key and then concentration as specified in [the plan](PLAN.md).
* [Errors and yield](performance.csv) average squared error first within drug, then across drugs. Correlation is unweighted Pearson. Average precision has equal total weight per drug and stays empty without positives. A single measured score above the target counts for this repeat test only. We report the [overlap and paired error differences](intervals.csv.gz) with 2,000 family bootstrap draws, preserving drug weighting. Negative differences favor the named method. Intervals are descriptive, with no correction for testing many methods. Four eligible medicines mean a four-place comparison, never a padded list.
* `direct` uses all accepted plates. `rest` uses all except the first designated by the earlier hash. `unshared` excludes every source project represented in the flagged inputs. The lung test had 356 cross-project matches, only 75 within range. The full stack lowered error 11% across these 356 but raised it 10% on the 75. Bone had 12 matches and none in range. Repeats within one screen do not provide new donors or independent laboratories.
* The [pooled reading](sensitivity.csv.gz) includes all eligible plates as a deliberately permissive check. Use the [lower current free estimate](peaks.csv) and omit bounds on total drug alone. The [impact table](impact.csv) keeps missing pairs blank, shows both plate-count rules and retains the earlier quality decisions. Growth uses the [same nearest measurement and thresholds](../individual_wells/tables.py) as before.

## Numerical check

Four of eight original fits stopped during a matrix factorization. At full training size neither could finish without intervention. The runs stopped at update 7 for seed 22 and 471 for seed 251. Reversing examples completed both full runs. The smaller 75% run at seed 251 also failed after reversing order. Every original and reordered failure is in its own `run_*.json`. Reordering changes batches.

The version-checked [precision diagnostic](precision.py) changes only the failed operation during that process. The regularized matrix has the form W Wᵀ + 0.001 I. Rounding the product in single precision can destroy positive definiteness. On the first failed batch for each full run, the smallest eigenvalue in the affected matrices was approximately −0.000764 and −0.019861. Recomputing from W in double precision gave +0.002023 and +0.001000. The fix retains the same diagonal, computes the penalty in double precision and returns to single precision. This is a research-side diagnostic. The published package is unchanged.

All eight original-order diagnostics finished. Across the two full runs we recomputed [two](precision_100_22.json) and [24](precision_100_251.json) operations. Every checkpoint preceding the first error matched the original proposals exactly. In a [replay of the previously scored growth panel](legacy.csv), the primary seed required one repair. The successful seed reproduced the original predictions within 10⁻¹². Both found six and two warnings in their in-range sets of ten. This check leaves the earlier test and the adoption rule unchanged.
