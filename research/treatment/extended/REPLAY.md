# Reproducing the wider search

## From the committed files

Use Python 3.11 with [the original package versions](../repurpose/requirements.txt), h5py 3.15.1 and scikit-learn 1.4.2. These checks work without downloading the raw matrix or training models. Run here.

```sh
unset MKL_CBWR
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B compare.py --check
python -B check_views.py --check
python -B test_extended.py
python -B ../../build.py --check
python -B ../../test_charts.py
```

The [frozen hashes](frozen.json) protect the pre-scoring inputs. The comparison checks the previously published measurements, exposure choices and thresholds before writing new files. The original [model panel](../repurpose/assays.csv) and [decisions](../coverage/current.csv) remain separate from [current.csv](current.csv), which includes the added medicines. The [website](../../../docs/index.html) and [public results](../../../docs/decisions.csv) now include the [exposure review](../bounds/README.md). This earlier snapshot remains available for replay. The azacitidine review uses the human studies from the osteoporosis project. A missing estimate in the two compiled sources is a separate question.

## From archived inputs

Use clean working copies of [COPD](https://github.com/difflabai/copd-perturb-gan), [osteoporosis](https://github.com/difflabai/osteoporosis-perturb-gan) and [Alzheimer’s](https://github.com/difflabai/alz-perturb-gan) containing this study. Set LUNG, BONE and NEURON to the three repositories. Use the pinned sources in [the original instructions](../repurpose/REPLAY.md) for LINCS (including cp_coeff_mat.gctx), TARGETS (Open Targets 26.09), PRODUCTS (the two dated product archives), BINDING (Sutherland supplementary tables) and PRISM (original growth inputs). The COPD [matrix access code](https://github.com/difflabai/copd-perturb-gan/blob/bae2a21799608d0a49ab7b5d716045c1f9d88204/research/treatment/repurpose/measurements.py) reads the same 978 landmark genes. Use an empty CACHE directory and place e-Drug3D_2118.zip and e-Drug3D_2118_PK.csv from [this exact release](https://zenodo.org/records/17063565) there. Files in the study directories are regenerated during a full replay.

```sh
set -e
unset MKL_CBWR
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LUNG BONE NEURON LINCS TARGETS
cd "$LUNG/research/treatment/extended"
python -B roster.py "$CACHE" "$PRODUCTS" --refresh --compilation "$BINDING"
for repo in "$BONE" "$NEURON"
do
    cd "$repo/research/treatment/extended"
    python -B roster.py "$CACHE" "$PRODUCTS"
done
cd "$LUNG/research/treatment/extended"
python -B recover.py "$CACHE" --rna --growth "$PRISM"
for repo in "$LUNG" "$BONE" "$NEURON"
do
    cd "$repo/research/treatment/extended"
    python -B compare.py --cache "$CACHE" --check
    python -B check_views.py --cache "$CACHE" --check
    python -B test_extended.py
    python -B ../../build.py --check
    git diff --exit-code -- .
done
cd "$BONE/research/treatment/extended"
python -B trace_bone.py --check
```

Rebuilding the roster is optional and requires the dated archives. With committed rosters, start at recover.py. The matrix is read once across the three projects. The high-quality indicator and inclusion flag are separate. In the bone trace all 24-hour bortezomib records through the reference peak for its exact perturbation ID are retained. Only THP1 records passing quality control can enter the primary evaluation.

## Interpreting the tables

- [Enrollment](enrolled.csv) gives the parent and the chosen high and low concentrations in µM before reading responses. The first source takes priority. The second fills gaps and provides a sensitivity check. The blood peak here estimates free drug. It does not give time at that level or local tissue exposure.
- [Results](results.csv) gives both source-specific decisions and the primary decision. [Windows](windows.csv) lists the alternative choices for missing peaks. The lower boundary is inclusive and an empty upper boundary means infinity. Growth is a fraction of untreated growth at the nearest tested concentration within a factor of two. The same growth record can be shared.
- [Signals](signals.csv.gz) rescores each average measured expression profile against the original and ParticleGAN reference patterns. A higher score indicates a stronger change opposite to that pattern. [The exploratory review](in_range.csv) also checks growth and, where available, separate human reference patterns. A shared drug response stays one observation.
