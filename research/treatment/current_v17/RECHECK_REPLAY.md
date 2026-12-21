# Replay the three retest comparisons

20 December 2026 · [Study design](RECHECK_PLAN.md) · [Family holdout and decision rule](RECHECK_FIT_PLAN.md) · [Results](RECHECK.md)

Check out [COPD](https://github.com/difflabai/copd-perturb-gan), [osteoporosis](https://github.com/difflabai/osteoporosis-perturb-gan) and [Alzheimer’s](https://github.com/difflabai/alz-perturb-gan) together. Export LUNG, BONE and NEURON as absolute checkout roots in that order. Use the [archived environment](../requirements-0.19.0.txt) with Python 3.11, RDKit, PyTorch, scikit-learn, transformers, tokenizers and the published ParticleGAN 0.19.0 wheel. Each directory contains its own stored scores, selections, fit details and outcomes. Run these blocks from `research/treatment/current_v17` in each study.

```bash
export PYTHONPATH="..:../trial_effects"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0
python -B -m unittest test_recheck test_recheck_more
python -B recheck_fit.py --check
python -B recheck_eval.py --check
python -B recheck_chart.py --check
```

This recomputes the fitted predictors and rankings, verifies the archived neural predictions and uses all proposal checkpoints. It does not download data or repeat generator training. For a full CPU retraining, use `python -B recheck_fit.py --refit --check` in the matching environment. For the original fit on a clean output directory use `--refit` alone. Two seeds, four groups, three training sizes and the eight additional full-size checks give 88 fits. Each model sees its own training portion. The candidate list, first and later calls come from a retrospective cohort.

## Rebuild the inputs

Use an absolute external scratch directory `$work` with a `screens` subdirectory and the verified structure and [ChEMBL 37 files](../original_screens/REPLAY.md). The legacy downloader imports only public assay archives, including the [submitted measurement fields](../original_screens/files.csv). With HTTP ranges enabled, run the download once from the COPD project.

```bash
python -B ../original_screens/obtain.py "$work/screens" --all
PYTHONPATH=../original_screens python -B - "$work/screens" <<'PY'
import sys
from pathlib import Path
from obtain import collect
collect(Path(sys.argv[1]), [1558,1559,1694,720695,720696,720716,675413,1237000])
PY
mkdir -p "$work/union"
for root in "$LUNG" "$BONE" "$NEURON"
do
  cat "$root/research/treatment/current_v17/recheck/index/cids"
done | sort -nu > "$work/union/cids"
python -B ../original_screens/structures.py "$work/CID-InChI-Key.gz" "$work/union"
test ! -s "$work/union/unresolved"
```

The verified December snapshot resolved all 3,742 distinct IDs in that union. See the [expected MD5](../original_screens/structures.py). Do not replace unverified IDs with name matches. Supply the [frozen ChemBERTa files](https://huggingface.co/DeepChem/ChemBERTa-77M-MTR/tree/66b895cab8adebea0cb59a8effa66b2020f204ca) as `$work/model` using the [recorded hashes](../transfer/sources.sha256). The neuron network is included in the Alzheimer’s checkout. Now run from each project.

```bash
python -B recheck_ids.py "$work" --check
python -B recheck_material.py "$work/union/sample.tsv" "$work/chembl_37.db" --check
MEDROOT="$work" python -B recheck_chem.py --check
if [ -f recheck/readings.json ]; then
  python -B recheck_first.py "$work" --check
fi
python -B recheck_read.py "$work" --check
python -B recheck_more.py "$work/screens" --check
```

The last script reports [additional checks](recheck/additional_counts.csv) for matching compound IDs, enforces identical full structural keys and marks whether each came from the same submission. In each later series it requires all calls to come from one submission. Later assays are exploratory and have no role in fitting, choosing or grading the original lists. Only the requested activity direction counts as a pass. In the control assays inactivity counts as a pass. Unknowns remain unknown unless a recorded result already rules out a combined pass.

PubChem assay data are attributed to their depositors in the linked study records and distributed by [NCBI](https://ftp.ncbi.nlm.nih.gov/pubchem/Bioassay/CSV/Data/). Chemical registration and parent mappings adapted from [ChEMBL 37, EMBL-EBI](https://www.ebi.ac.uk/chembl/) are shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). A parent or test form with maximum phase 4 is a lead for checking availability. It need not be a current human product.
