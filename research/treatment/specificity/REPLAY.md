# Reproduce the three-pattern comparison

[Plan before scoring](https://github.com/difflabai/alz-perturb-gan/blob/760f3324916de41a043c054af8fee9a524869277/research/treatment/specificity/PLAN.md) · [Frozen predictions](https://github.com/difflabai/alz-perturb-gan/tree/4bab15e26b1ce02b7315e76298f112922ec3e406/research/treatment/specificity) · [SHA-256 inputs and lists](frozen.json)

## In this directory

Python 3.11 with NumPy 1.26.4 and pandas 1.5.3 suffices for a replay of the saved proposals. The scripts run from this directory.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -B learn.py --check
python3 -B score.py --check
python3 -B -m unittest -q test_patterns
python3 -B ../../build.py --check
python3 -B ../../test_charts.py
```

For fresh extraction and training, install the [pinned training requirements](../repurpose/requirements.txt). Use the [three source revisions](PLAN.md#fixed-sources) with the scripts here. Set LUNG, BONE and NEURON to the three checkout roots. Use the same LINCS metadata as in the [individual well replay](../individual_wells/REPLAY.md). Set WELLS to that replay’s cache and PRODUCTS to the *parent directory* of the alz/other.npz file created by [measurements.py](../repurpose/REPLAY.md). Only the input step of that search is needed. We verified the project hashes, sample matrices, gene order, transfer rows and projections onto the earlier full directions. Raw archives contain multiple panels. The training stage indexes development samples before any projection. Share only the other reference patterns and the list of overlapping keys across studies.

```sh
export PYTHONHASHSEED=0
python -B project_patterns.py development "$WELLS" --products "$PRODUCTS" --check
python -B learn.py --retrain --check
python -B project_patterns.py listed "$WELLS" --check
python -B score.py --check
```

Use [ParticleGAN 0.18.1](https://pypi.org/project/particlegan/0.18.1/) on CPU and the [primary ALZ v17 settings](../repurpose/release.py). Both fresh fits reproduced the archived proposals here with PyTorch 2.14.1. Keep the numerical environment fixed. Reading saved vectors in contiguous row order avoids a 2 × 10⁻¹⁹ change in a spread diagnostic. No list changed. The test replays the proposals even on machines without PyTorch.

## Where each number comes from

* [Reference patterns](patterns.csv.gz), [other cell responses](other.csv.gz) and [development measurements](development.csv.gz) come from the existing individual [L1000](https://pmc.ncbi.nlm.nih.gov/articles/PMC5990023/) and SigCom data. The projections compare 24-hour drug profiles with measured and separately generated disease contrasts. Names ending in **osteo** refer to cell maturation. The scope of each contrast is in the [plan](PLAN.md). Some proxy cell lines are cancers. The reference data, cell line, perturbations, exposure and clinical outcomes have different sources.
* [Training labels](train.csv) use only the other four folds for scaling each development drug. The model inputs already contain the original out-of-family predictions. The [fixed thresholds](calibration.csv) for evaluation use all 162 development compounds, separately for each of 12 comparisons. Standardize within each cell line and reading with population standard deviations. All 169 evaluation medicines in 151 families had complete high-level readings. The original ChEMBL ID orders ties. These are technical repeats, often from the same experiment series. All patient and donor counts remain unchanged.
* The refit uses the [original features](../repurpose/development.csv) including earlier drug and assay networks, measured cell responses and frozen [CellGemma](https://huggingface.co/google/cellgemma-e4b) representations. There was no new CellGemma training or new patient inference. [Trace](trace.csv) records the number of distinct unordered lists among 24 proposals at each step. At step 1,200, each seed produced only one list on fold 3. That limits the choices available for screening. [Weights](weights.csv), [proposals](proposals.csv.gz) and [all scores](scores.csv.gz) preserve both attempts.
* [Counts](outcomes.csv) include all high matches, any lower matches and their overlap. [The other two targets](patterns_compared.csv) show the alternative results on exactly the same samples. [Controls](adjusted.csv.gz) require all plates to have four solvent wells. 113 medicines had enough solvent measurements to check all their plates. None of the four high-level matches was among them. A blank assessment denotes missingness. The lower match uses the closest lower **RNA** level with at least two plates. Growth uses the [existing PRISM rule](../individual_wells/tables.py) at the nearest available anchor within a factor of two. The panel median requires at least 100 cell lines. These are separate studies and the concentrations can differ.
* The two final searches each have 50 [paired comparisons](comparisons.csv), including diagnostic checkpoints. A positive difference favors the refit. The fixed-list reweighting intervals describe the average margin. They cannot account for shared source plates or clinical uncertainty. No two-run win. The [older rule](../shared_tests/measurements.csv) and its overlap were added after scoring for interpretation. They did not enter the ranking or selection criterion. The frozen clinical and two-level lab verdicts are unchanged.
