# Reproducing the comparisons in other cells

[Read the results](README.md) · [Study rules](PROTOCOL.md) · [All target-cell decisions](../bounds/current.csv)

## Check from this folder

Use Python 3.11, the [pinned libraries](../repurpose/requirements.txt), scikit-learn 1.4.2 and h5py 3.15.1. The first check replays the comparisons, including the original lower-level model predictions and family resampling. The second runs the regression tests. They require no new training or data download.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset MKL_CBWR
python -B evaluate.py --check
python -B test_pairs.py
```

## Read the tables

- [Registered doses](plan.csv) contains medicines with a single active blood estimate. Concentrations are nominal µM. `observed` marks an existing pair in the target cells, `planned` a pair for which new target measurements would complete the comparison given the growth data, and `unplanned` the remaining gaps. The analysis excludes uncertain and missing peaks. The study-dependent example in the osteoporosis report has no single peak.
- [Matched lines](matched.csv) records both concentrations, including nearest levels and the extra analysis excluding shared projects. [Source identifiers](sources.csv.gz) lists every non-target signature needed before filtering by project. [Families](families.csv) records chemical groups used for resampling and for excluding relatives of listed drugs from the development baseline.
- [Individual readings](readings.csv.gz) gives measured gene scores and matched growth data. `direct` uses the measured disease pattern. `separate` uses the ParticleGAN 0.18.1 reference pattern. Both score the same drug profiles and do not add observations. [Individual results](lines.csv.gz) preserves both sides of each pair. [Grouped scores](paired.csv) counts each alternative line once. For even counts we use the arithmetic mean of the middle two paired scores. The primary score is the median of the two-level minimum by line. Taking the minimum after finding the median at each level can give a different answer.
- [Remaining gaps](missing.csv) includes every unresolved medicine with a single estimate. Columns starting with `near` require two levels close to the registered follow-up pair. Columns starting with `any` use the highest eligible pair in each line at or below the blood estimate. Counts of lines are dependent. Do not treat them as independent patients, donors or trials. A blank means no applicable measurement.
- [Target comparisons](comparison.csv) lists the two measured levels and predictions. `distinct` omits signatures sharing the project prefix of either target level. `frozen_available` requires two earlier predictions in the [frozen listed panel](../levels/PROTOCOL.md) below 10 µM. [Performance](performance.csv) includes the no-transfer comparison, signed paired error differences, rank correlations and family intervals. An error difference below zero favors the method over the baseline. No inference here measures a functional outcome.
- [Archive checks](extra.json) and [individual historical rows](legacy.csv) cover the fixed-estimate gaps. We kept the legacy records at their deposited nominal values and did not combine releases. For sci-Plex, `missing_target_comparison` means the drug belongs to this fixed-estimate group of unresolved medicines.

## Recreate from the primary records

Use the [same LINCS matrix, LINCS metadata, Open Targets 26.09 and PRISM archive](../extended/REPLAY.md) as the all-level search. Set `LUNG`, `BONE`, `NEURON`, `LINCS` and `TARGETS` as in that guide, using checkouts with this folder. Set a shared writable `CACHE`. Place the identical `growth.csv.gz` from the all-level search under `$CACHE/ext/`. From this folder in COPD run the following once.

```sh
export LUNG BONE NEURON LINCS TARGETS CACHE
python -B register.py "$CACHE/paired" --prepare --check
python -B matrix.py "$CACHE/paired"
```

The extraction should report 6,992 distinct signatures. Across diseases we share some non-target measurements. [measure.py](measure.py) checks the full SHA-256 of the matrix subset in the registered order and the growth archive. In each of the three checkouts run the following in this folder.

```sh
python -B register.py "$CACHE/paired" --check
python -B measure.py "$CACHE/paired" --check
python -B evaluate.py --check
```

The blood comparison uses a maximum, not a required sustained concentration. Estimates from blood need not represent free drug in tissue or in the culture medium. Growth comes from the separate PRISM panel with the original factor-of-two rule, including A549 for COPD. It cannot prove safety in the cell lines used here.

## Earlier releases

Use [GSE92742](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92742) and [GSE70138](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70138). Put the four compressed metadata files listed with full hashes in [archives.py](archives.py) under `$CACHE/legacy/`. Download from the [first supplement](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/) and [second supplement](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/). Put the [same sci-Plex 3 files](../levels/REPLAY.md) including the annotated HDF5 file, well table and original cell annotations in `$CACHE/`. Then run `python -B archives.py "$CACHE" --check` in each checkout.
