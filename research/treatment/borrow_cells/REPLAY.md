# Reproduce the extra-lab test

[First plan](https://github.com/difflabai/alz-perturb-gan/tree/b5fc56bb0b49a1a1717dfdfe6d69cd6d29cd117e/research/treatment/borrow_cells/PLAN.md) · [First predictions](https://github.com/difflabai/alz-perturb-gan/tree/f28a86a8769ed00422579c1f3a0d36a3cc5fa7bf/research/treatment/borrow_cells/lists.json) · [Other-family plan](https://github.com/difflabai/alz-perturb-gan/tree/fab3924b5472be1244dde69a03f5bfc44ed6a4d7/research/treatment/borrow_cells/HISTORY.md) · [Other-family picks](https://github.com/difflabai/alz-perturb-gan/tree/3f4b3b963ebee3e5fa2405f09e81f97d8faeecb3/research/treatment/borrow_cells/history_lists.json) · [Model results](MODELS.md)

## From the saved tables

Run in this directory on Python 3.11 with NumPy 1.26.4, pandas 1.5.3 and SciPy 1.16.0. No private patient records, authentication or model downloads needed for this part.

```sh
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
unset MKL_CBWR
python3 -B freeze.py --check
python3 -B history.py --check
python3 -B judge.py --check
python3 -B follow.py --check
python3 -B plates.py --check
python3 -B -m unittest test_borrow
```

The first two scripts check the saved scores, hashes, selections and order of ties. The remaining scripts compare the original calls and plate-level repeats, count unknowns, check family uncertainty, replay the test shuffles and regenerate the exposure checks. [Earlier single-level outcomes](../repurpose/assays.csv) · [Eligible groups](../shared_tests/eligible.csv) · [Repeat rule](../shared_tests/PLAN.md) · [Other-family wells](../wider_plates/PLAN.md) · [Unresolved plans](../active_parent/plans.csv)

## From the source profiles

The extra source is the [Perturb-Seqr download](https://perturbseqr.maayanlab.cloud/download) of Ginkgo Datapoints / [Virtual Cell Pharmacology Initiative](https://thevirtualcell.com/) ReFRAME drug responses, from the Calibr-Skaggs collection at Scripps Research. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We matched structures, aligned and normalized genes and derived summaries and predictions. No endorsement is implied. Use [the pinned identities and hashes](https://github.com/difflabai/osteoporosis-perturb-gan/tree/2034d7ccc94732c6003f3b7e1430a3c8a753e9a1/research/treatment/reframe/REPLAY.md). Take the uncompressed DESeq2 matrix and the exact [chemical identity CSV](https://github.com/difflabai/osteoporosis-perturb-gan/tree/2034d7ccc94732c6003f3b7e1430a3c8a753e9a1/research/treatment/reframe/identities.csv). Each source ID is an aggregate for THP-1 at 10 µM after 24 hours. A leukemia cell response cannot fill an airway or nerve cell outcome.

Use the [model environment](../repurpose/requirements.txt) on CPU, the [original other-cell inputs](../repurpose/REPLAY.md) and the [chemical cache](../growth_transfer/REPLAY.md). Set BRIDGE to the folder containing `alz-chemical.npz`. Set PRODUCTS to the parent of the `alz` folder containing `other.npz` and a copy of the saved [inputs](../repurpose/inputs.csv). Set GX to a new work directory outside Git. Keep the environment variables in the first block.

```sh
set -e
mkdir -p "$GX"
curl -fsSL https://perturbseqr.s3.amazonaws.com/ginkgo-reframe-deseq2.h5ad.zip -o "$GX/data.zip"
printf '%s  %s\n' 0b3be1a88484ae16ab5cfbeefe583ff0ea81da24f043f13cb01860914b0e9b8c "$GX/data.zip" | sha256sum -c -
unzip -o "$GX/data.zip" deseq2.h5ad -d "$GX"
curl -fsSL https://raw.githubusercontent.com/difflabai/osteoporosis-perturb-gan/2034d7ccc94732c6003f3b7e1430a3c8a753e9a1/research/treatment/reframe/identities.csv -o "$GX/identities.csv"
python -B extract.py "$GX/deseq2.h5ad" "$GX/identities.csv" "$GX/cache" --check
python -B features.py "$GX/cache" "$PRODUCTS" "$BRIDGE" --check
for mode in with without; do
  for seed in 22 251; do
    python -B fit.py "$mode" "$seed" --check
  done
done
python -B history.py "$GX/deseq2.h5ad" "$GX/identities.csv" "$GX/cache" "$PRODUCTS" "$BRIDGE" --check
```

The stored [ParticleGAN specification](../formulation.source.json) supplies the ALZ Unified v17 parameters. The [release adapter](../repurpose/release.py) pins the 0.18.1 wheel. The earlier double-seed, donor-balanced refit hashes are checked before reusing CellGemma inputs. The new work trains 16-weight search models and regressions, with no new cell generator or CellGemma fitting. Numerical failures, example order, proposals, weights and dispersion for each run are saved alongside the scores. Checks compare decompressed bytes for gzip files. Reproduction on a different BLAS, Torch version or architecture may differ.

## Reading the files

* [By source](by_id.csv) and [by drug](profiles.csv) use the complete chemical key, with no name-based merging. Center and scale using the available genes in each response. Require 90% of 936 shared genes per ID, then average usable IDs per drug. Unavailable calibrated inputs default to the in-fold mean. The missing-data control appends a single indicator to the regression.
* [Predictions](scores.csv.gz) has 95 complete orders including 33 earlier ones and two raw-score orders on measured subsets. [Selections](lists.json) use ten places, ties by drug key. A `profiles` suffix means the same question among drugs with extra profiles only. Each legacy model uses the earlier family scheme. New analyses group by the cross-project family. [Follow-up](follow.csv) keeps the original list fixed. The separate [paired bounds](differences.csv) for those lists cancel common choices before assigning either outcome to each outstanding drug.
* For each head-to-head difference, resample family contributions to the fixed lists 10,000 times, including zero contributions. For the exact test flip the sign of the net contribution in each informative family. This describes uncertainty conditional on the lists. It does not refit the ranking after each draw. With no positives, average precision is undefined. Rank correlation for repeats uses the weaker of the two scores at the relevant levels.
* [Other families](history_drugs.csv) have approval histories in the original source. This is a separate test, without adding them to the listed group. [Other-family repeat checks](history_repeats.csv) and [entinostat exposure scenarios](entinostat_peaks.csv) are descriptive follow-up. The same entinostat calculations were applied in each study. [Source notes](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/borrow_cells/ENTINOSTAT.md) explain populations and limitations.
