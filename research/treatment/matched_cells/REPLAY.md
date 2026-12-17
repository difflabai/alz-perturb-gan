# Reproduce the two-level comparison

The [design](https://github.com/difflabai/alz-perturb-gan/commit/8d1b3f12792c0d6ea2dd244cb7bcf04d32f6d50e), [eligibility](https://github.com/difflabai/alz-perturb-gan/commit/a224aac095b8012ae671a2e579e8fdb30f086d02) and [predictions with ten picks per method](https://github.com/difflabai/alz-perturb-gan/commit/c0cfe724eb47174b7d710cd83b2a4ce9dc272cf2) were pushed in order before comparing the picks to the listed outcomes. Other work already used the public target data. Treat this as retrospective. No cross-project count is an independent replication.

## Check the local files

Run here with Python 3.11, NumPy 1.26.4, pandas 1.5.3 and SciPy 1.16.0. The extractions also used h5py 3.15.1. Use single-threaded CPU math throughout.

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
python -B pairs.py --check
python -B features.py --check
python -B fit.py --replay --check
python -B evaluate.py --check
python -B -m unittest test_matched
python -B ../../build.py --check
```

For a fresh fit, install the [pinned ParticleGAN wheel](../repurpose/release.py) and project dependencies including torch 2.14.1. Use `python -B fit.py --check`. The [ALZ unified_v17 generator](../repurpose/search.py) proposed 16 continuous weights at each checkpoint. The two 1,200-step runs finished in their original order. [Seed 22](training_22.json) · [Seed 251](training_251.json). Saved proposals let you replay every list without the training stack. Last-bit and training differences may arise with other software builds.

## Rebuild from public data

Use separate checkouts with the same treatment folders. Set LUNG, BONE and NEURON to their repository roots, LINCS to the pinned LINCS 2020 metadata including cellinfo_beta.txt and LEGACY to the earlier chemical files. Follow [individual wells](../individual_wells/REPLAY.md) and [chemical identities](../wider_plates/REPLAY.md). Use a fresh directory CACHE outside version control. The input download is common to all three. A positive worker count requests the [individual profiles](https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/level4/level4_beta_trt_cp_n1805898x12328.gctx) by range. Without that flag the command only builds metadata.

```sh
set -e
export LUNG BONE NEURON LINCS LEGACY CACHE
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B fetch.py "$CACHE" "$LINCS/instinfo_beta.txt" --workers 9
python -B materials_audit.py "$CACHE" "$LINCS" "$LEGACY" --check
python -B pairs.py --check
python -B project_source.py "$CACHE" --check
python -B features.py --check
python -B fit.py --check
python -B evaluate.py --check
```

* The common extraction selected 205,223 detections by parent and concentration. It contains the 978 landmark genes. SHA-256 of the contiguous float32 array was `0264a00430518e35b628d191ce3f34cbdc31f5432088f3770e7d65213bc0f7f7`. The [study-specific hashes](matrix.json) cover the rows used here. [Material checks](materials.csv) and [eligibility](cohort.csv) include exclusions. A parent outside the saved feature panel can contribute to the coverage audit only.
* We used 56 development drugs in 54 families. See the [inputs](features.csv), [transformations](transforms.csv), [fitted linear models and smaller training sets](ridge.csv), [selection by fold](search.csv), [frozen weights](weights.csv) and [predictions](predictions.csv.gz). The smaller sets change the fit above the archived features. The underlying encoders were not retrained. Folds exclude relatives from selection as defined in the [saved comparison](../borrow_cells/PLAN.md). Lines and plates are technical groupings. Some experiments, including plates used at multiple levels, are shared.
* We rank by the minimum of first plate and combined remaining plates at each of two levels. The plate order is fixed by hash. The threshold comes from [other drugs](../individual_wells/cutoffs.csv). [Scores by line](lines.csv.gz) and [summary](sources.csv) keep unconstrained pairs, pairs below the blood estimate and planned tests separate. A different project code excludes shared projects within LINCS. It cannot establish a separate lab.
* [Results](results.csv) and [paired differences](paired.csv) use 2,000 whole-family resamples. Each draw ranks the sampled drugs again, including repeated families. The decision uses the stronger of the median and the old linear fit in each draw. The separate named differences use the same two methods in every draw. These percentile intervals condition on fitted scores. They omit training uncertainty and multiple comparison adjustment. With no observed hits, zero-width hit intervals describe this sample alone. A group of two is too small to report a correlation.
* **Audit added after scoring.** We noticed that the nearest PRISM concentration could serve both levels. The initial call is retained as nearest_call. A single quiet reading becomes unknown in growth. A warning still counts. We then used the [existing screen and cell coverage rules](../growth_panels/REPLAY.md) across PRISM, its earlier run, CTRP, legacy NCI and HTS384. Within one screen we searched all distinct ordered pairs within a factor of two of the two target levels. We minimized the larger ratio, then the product, then the levels, without using the outcome. We counted a warning anywhere within that window against the pair. [All matches](growth.csv.gz) preserve the nearest alternatives, [warnings](warnings.csv.gz) identify conflicts, and extra_clear in [outcomes](outcomes.csv) records support by at least one screen without any warning. Screens can share cell lines and sample material. No gene ranking, gene outcome or earlier lab classification changed. An 80% signal is a screening rule, never a safety estimate.

The [missing results table](gaps.csv) contains every listed medicine. The outside columns refer to two exact levels under the earlier blood bound in at least three other lines. The plan columns allow a nearby pair and mark its purpose. Empty fields mean unavailable or outside that question. No drug inherits another cell type’s result.
