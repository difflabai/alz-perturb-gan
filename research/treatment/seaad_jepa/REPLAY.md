# How to reproduce the comparison

Start from this directory in a clean clone of the research branch. Keep private inputs, model weights, donor-level statistics and generated populations outside the checkout. The tables in this directory contain aggregate statistics. The scripts use existing study archives. There is a separate path for testing the marker directly from public data.

## Audit the published tables

Run these two commands from this directory with Python 3.11 or newer. Both work offline using only the standard library.

```bash
python3 verify.py
python3 figures.py --check
```

These check arithmetic, design coverage, matches between files, the decision and reproducibility of the figures. They cannot authenticate the private inputs. The analysis tests below ran on CPU with both ParticleGAN releases.

## Check the public counts without a GPU or access to the study archives

The [PsychAD MSSM collection](https://cellxgene.cziscience.com/collections/84ce6837-548d-4a1f-919f-0bc0d9a3952f) is from CELLxGENE Census 2025-11-17. We used dataset `37a17b78-4864-4a42-b67b-31c00962795a`, version `83bb53d2-7eb5-44e1-997e-4875050e104a`. See the [selection and fetch instructions](../../../paper_watch/notes/psychad_cross_disorder.md) and [dataset source](https://psych-ad.org/data/). Use the pinned Census version. An extract from a different release may represent a different population.

Use Python 3.11. The data environment used NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, h5py 3.16.0, anndata 0.12.19 and cellxgene-census 1.18.0. The analysis used NumPy 1.26.4, SciPy 1.16.0, scikit-learn 1.4.2 and h5py 3.15.1. Point `DATA_PY` and `PY` at their respective Python executables. Set `WORK` to a private, writable working directory outside the repository. After obtaining the extract, all remaining steps run offline with installed dependencies.

```bash
set -eu
umask 077
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$WORK/public"
"$DATA_PY" ../../../paper_watch/scripts/fetch_psychad.py "$WORK/public"
PSY="$WORK/public/psychad-mssm-microglia.h5ad"
for script in external marker_checks detection; do
  "$PY" "$script.py" --psychad "$PSY" --out "$WORK/public-check"
done
```

The [source verifier](psychad_source.py) checks the exact file digest or, if the HDF5 packaging differs, an exact digest of the decoded row and column annotations, sparse layout and counts. The [two implementations](CHECKS.md) start from different identifiers for the same gene. The second one streams the count blocks and calculates its own donor averages. It also checks the first implementation's means before reporting results. The public-only run omits the SEA-AD rows, subtype decomposition and cross-cohort transfer.

## Test the GAN code with artificial data

The analysis environment also used PyTorch 2.14.1 with CUDA 13.0 for generation. CPU PyTorch is sufficient for these tests. Install the two ParticleGAN wheels separately with `--no-deps` in this environment. Verify the SHA-256 of each downloaded wheel.

| Version | Purpose | SHA-256 |
|---|---|---|
| [0.9.7](https://pypi.org/project/particlegan/0.9.7/) | Historical experiment | `8e6e748c84984e9fe979261c262e0a1300fe1225d1f3bc63c6d6a2e2f94c8189` |
| [0.20.0](https://pypi.org/project/particlegan/0.20.0/) | Three-fold experiment | `c2e29cb04b49ab490e63295887d2a75a1d2890f36d6224fecb8c8bce8018d344` |

```bash
for v in 0.9.7 0.20.0; do
  "$PY" -m pip download --only-binary=:all: --no-deps -d "$WORK/wheels" "particlegan==$v"
done
sha256sum "$WORK"/wheels/particlegan-*.whl
```

After checking the two digests run the tests in separate processes.

```bash
for v in 0.9.7 0.20.0; do
  "$PY" -m pip install --no-deps --target "$WORK/env/$v" "$WORK"/wheels/particlegan-"$v"-*.whl
  PYTHONPATH="$WORK/env/$v" CUDA_VISIBLE_DEVICES="" "$PY" -m unittest -v test_study test_checks test_pipeline
done
```

The end-to-end test creates artificial donor profiles and predictions. It verifies the published arithmetic and rejects missing seeds, altered errors and a reversed decision. The other tests exercise real GAN updates with small synthetic counts, gradients to the generator, fixed encoder parameters, warm-up pairing, same-donor controls, donor weighting, withheld stages, the decision rule, exact sampling probabilities and strict checkpoint restoration. The two releases register different prior state. Restoring each recipe's policy before loading the checkpoint preserves its stored initial reference moments. A missing key must stop inference.

## Recover the original inputs with authorized local data

Set `ARCHIVE` to the local study root with the following files. [SEA-AD](https://brain-map.org/consortia/sea-ad) is the source study. A public clone alone cannot reproduce the old model weights. The analytic [split record](../../../analysis/improve_20261109/folds.json), [cache builder](../../../analysis/improve_20261109/README.md) and [original inference plan](../../../analysis/primamente_inference_hypothesis_plan_20261108.json) document the inputs. The loader checks the archived hashes. Do not pass the separate sealed evaluation partition.

* `runs/improve_20261109/caches` with the original wide and HVG panels.
* `artifacts/primamente-t005-gene-inference-20261108/real_training_donor_summaries.npz` with the historical training panel and subtype totals.
* `data/calibration_fold0` with the corresponding calibration panel counts and metadata.
* `runs` with the five archived training attempts and the three [pinned checkpoints](archive_hashes.json) per seed.

```bash
prepare_split () {
  runtime="$1"
  shift
  "$runtime" prepare.py --cache "$ARCHIVE/runs/improve_20261109/caches" \
    --totals "$ARCHIVE/artifacts/primamente-t005-gene-inference-20261108/real_training_donor_summaries.npz" \
    --calibration "$ARCHIVE/data/calibration_fold0" --out "$WORK/input" --folds "$@"
}
prepare_split "$DATA_PY" original
prepare_split "$PY" 0 1 2
"$PY" encoder.py --inputs "$WORK/input" --out "$WORK/enc"
```

The count reconstruction joins by cell identity and reorders genes using the original panel. It requires exact recovery of the archived training sparse matrix, all six subtype counts and a maximum absolute difference below 0.001 for the stored log sums. The historical PCA is refitted on those training cells. Other splits use the corresponding training-only HVG selections and archived PCA transformations. Training scripts only open the training half of a prepared split. The [model](model.py) pins the vendored comparison code by hash.

## Fit the registered models

The device names below match the study. Set both variables to the same device to work on a single card. Run one writer per fit. For a CPU exercise use `cpu` for both devices. Timings, random streams and round-off vary by placement. Compare arms within the same placement. The [hybrid path](hybrid.py) transfers packed parameters and latent samples to the GPU and returns differentiable bag features to the CPU. The regularizer and optimizer remain the ones in the selected ParticleGAN release.

```bash
G0=cuda:0
G1=cuda:1
fit_split () {
  fold="$1"
  card="$2"
  shift 2
  "$PY" train.py --inputs "$WORK/input" --enc "$WORK/enc" --out "$WORK/models" \
    --fold "$fold" --device "$card" --split-compute --arms "$@"
}
export PYTHONPATH="$WORK/env/0.9.7"
fit_split original "$G1" pca jepa
export PYTHONPATH="$WORK/env/0.20.0"
fit_split 0 "$G0" pca raw jepa recon
fit_split 1 "$G1" pca raw jepa recon
fit_split 2 "$G0" pca raw jepa recon
```

Each completed fit has a receipt with the input digest, initializations, code hashes, first-step gradients, losses and weight digests. A short run via `--timing` writes to a different directory. Reusing completed outputs requires matching settings and checkpoint hashes. Start a fresh working directory after changing source or dependencies. The committed [protocol](PROTOCOL.md) distinguishes the historical GPU-only timing test from the paired fits.

## Sample and score

The signed marker uses log-normalized panel expression. The main profile score uses training standard deviations across all panel genes. Simulations share schedules of training-only library sizes across pathology groups. Each donor receives equal weight within its stage. The wider check scores every development donor once using their out-of-fold prediction. Pool squared errors before taking the root. Keep the simulation draws and donor counts separate.

```bash
sample_split () {
  "$PY" predict.py --device "$G1" --inputs "$WORK/input" --models "$WORK/models" \
    --out "$WORK/pred" "$@"
}
export PYTHONPATH="$WORK/env/0.9.7"
sample_split --folds original --arms archived pca jepa --archive "$ARCHIVE/runs"
export PYTHONPATH="$WORK/env/0.20.0"
sample_split --folds 0 1 2 --arms pca raw jepa recon
"$PY" diagnostics.py --inputs "$WORK/input" --enc "$WORK/enc" \
  --pred "$WORK/pred" --out "$WORK/diagnostics"
"$PY" score.py --device "$G1" --inputs "$WORK/input" --models "$WORK/models" \
  --pred "$WORK/pred" --out "$WORK/scored"
for option in --psychad --pred; do
  source_path="$PSY"
  if [ "$option" = --pred ]; then source_path="$WORK/pred"; fi
  "$PY" external.py --inputs "$WORK/input" --private "$WORK/private" \
    --out "$WORK/external" "$option" "$source_path"
  "$PY" detection.py --inputs "$WORK/input" --out "$WORK/external" "$option" "$source_path"
done
"$PY" marker_checks.py --inputs "$WORK/input" --psychad "$PSY" --out "$WORK/external"
```

The sampled profiles include private cell probes for distribution checks. Keep those files, the pooled gene vectors, model states, diagnostics logs and input archives out of version control. The charts use aggregate CSVs. Verify them from the checkout with `python3 figures.py --check`.

## Check the stage controls

```bash
"$PY" stages.py --inputs "$WORK/input" --out "$WORK/stages-only"
"$PY" stages.py --inputs "$WORK/input" --pred "$WORK/pred" --scored "$WORK/scored" --out "$WORK/stages"
```

The first command checks the measured controls alone. The second includes the GAN comparisons and checks the decomposed error against the independently scored results. The script permutes donors consistently across their appearances in the training and held partitions. See the [control design](STAGES.md).

Use `python3 verify.py --marker-only` to check the public count and storage arithmetic using only the Python standard library. Check the stage arithmetic with `python3 verify.py --controls-only`. This verifies calculations from the published summaries. Confirming the bootstrap intervals requires the underlying measurements.

## Check the teacher objective

The first command below downloads two small [Tissue-JEPA aggregate files](https://github.com/WeiminWu2000/Tissue-JEPA/tree/b268442da6329ea046732f1ae0cbd462bcaf6861/evidence) on the first run and verifies their digests. It requires only Python's standard library. The remaining commands use the original CPU training environment and prepared splits. They do not change the GAN benchmark.

```bash
python3 tissue_check.py --cache "$WORK/tissue" --out "$WORK/tissue.json"
"$PY" permuted_teacher.py --inputs "$WORK/input" --enc "$WORK/enc" --out "$WORK/teacher"
"$PY" pairing.py --inputs "$WORK/input" --enc "$WORK/enc" \
  --control "$WORK/teacher" --out "$WORK/pairing"
"$PY" pairing.py --inputs "$WORK/input" --enc "$WORK/enc" --control "$WORK/teacher" \
  --out "$WORK/pairing" --unwhitened
```

## Check where the error arose

These exploratory checks use the completed fits, frozen encoders, real inputs and simulated profiles. The independent audit reads training counts in float64 and averages the saved simulation blocks again. It recomputes the 37-donor errors and bootstrap draws without importing the original scoring code. The projection analysis also records the number of detected genes and how the choice of encoder influences error. [Design](GEOMETRY_PLAN.md) · [Results](GEOMETRY.md)

```bash
"$PY" geometry.py --inputs "$WORK/input" --enc "$WORK/enc" --pred "$WORK/pred" \
  --scored "$WORK/scored" --out "$WORK/geometric"
"$PY" audit.py --inputs "$WORK/input" --pred "$WORK/pred" --scored "$WORK/scored" \
  --out "$WORK/geometric"
```

## Prepare aggregate tables for review

After completing scoring and checks, `python3 public_tables.py --work "$WORK" --out "$WORK/aggregate-review"` selects approved columns from the scored, diagnostics, stages and external folders and runs the independent arithmetic audit. Use a new output folder. Per-seed and per-fold files omit stage-level scores. The separate PsychAD, pairing, storage, geometry and paired audit checks have their own aggregate outputs. Review their contents before sharing. There is no Git operation in these scripts.
