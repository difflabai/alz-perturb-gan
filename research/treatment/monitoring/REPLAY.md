# Reproduce the follow-up comparison

Work in the Alzheimer’s project in `research/treatment/monitoring`. Use the [research environment](../requirements.txt) with the ALZ repository at this commit and the COPD and osteoporosis repositories on their respective treatment PRs. The loaders check the sources against recorded SHA-256 values. All three [formulation files](../formulation.json) must agree byte for byte. The [original ALZ source](../formulation.source.json) and its hash remain separate. The only changes allowed in the active file are the release and wheel digest. Every new fit explicitly requires [ParticleGAN 0.18.1](https://pypi.org/project/particlegan/0.18.1/) and the ALZ `unified_v17` recipe. The wheel SHA-256 is `6376c5f4698f4a7979edca83673beae8c64060eb024c1145489747b0e6128385`.

Set `AD`, `LUNG` and `BONE` to the three local repository roots. In this example they are sibling checkouts. Keep source data and all intermediate files private, outside the repositories.

```sh
export AD="$(git rev-parse --show-toplevel)"
export LUNG="$(dirname "$AD")/copd-perturb-gan"
export BONE="$(dirname "$AD")/osteoporosis-perturb-gan"
export REVIEW="$(mktemp -d)" SOURCE="$(mktemp -d)"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$SOURCE/adclinical" "$SOURCE/clinical" "$SOURCE/rehab"
curl -fLsS 'https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0182123.s001&type=supplementary' -o "$SOURCE/adclinical/patch.xlsx"
curl -fLsS 'https://zenodo.org/api/records/3354118/files/2019-07%20DB_Osteo_BY-LT%20LSI.txt/content' -o "$SOURCE/clinical/BPpaper.txt"
curl -fLsS 'https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0349597.s001&type=supplementary' -o "$SOURCE/rehab/acbt.xlsx"
python -B -m unittest test_review
python -B participants.py
python -B freeze.py --baseline
python -B fit.py --train --resume
python -B freeze.py --write
git diff --exit-code -- fit_checks.csv fit_checks_181.csv freeze.csv
python -B freeze.py
python -B evaluate.py
python -B secondary.py
python -B why_same.py
python -B plot_review.py
python -B -m unittest test_secondary
```

We retrained all 54 fits in a new private directory. The [new log](fit_checks_181.csv) agrees with the [original 0.18.0 log](fit_checks.csv) in every field except the version. This includes all 162 hashes of generated draws. The 179 [frozen outputs](freeze.csv) also matched. Both training releases can be checked from their own caches. Use an empty directory for a new release. The driver rejects a mixed set of fits. The write step saves local predictions and the new version log while checking the original public outputs.

The training command can run in two processes with `--workers 2 --index 0` and `--workers 2 --index 1`. Finish both before freezing. Each fit saves numeric tensors, JSON prior settings and input signatures to the private cache. Resume replays every completed fit and recomputes incomplete ones. Strict replay checks scores and unrounded draws. Hardware and software differences may affect the final bits. Investigate discrepancies before scoring. The two training sizes use identical test groups.

The source checks include the original [99-person training matrix](https://github.com/difflabai/alz-perturb-gan/blob/93a08b07/research/activity_outcomes/fits/fold-1/primary-22.json), [three ALZ comparators](https://github.com/difflabai/alz-perturb-gan/blob/93a08b07/research/activity_outcomes/scores.csv), the earlier [six-variant coefficients](https://github.com/difflabai/osteoporosis-perturb-gan/blob/87f10f2/research/treatment/pharmacogenetics/coefficients.csv) and their held-country AUCs. The monitoring protocol fixes the budget, uncertainty calculation and decision criteria.

Source analyses use [Park et al.](https://doi.org/10.1371/journal.pone.0182123), [Marozik et al.](https://doi.org/10.1371/journal.pone.0221511) with [the July release](https://doi.org/10.5281/zenodo.3354118), and [Lai et al.](https://doi.org/10.1371/journal.pone.0349597). We recomputed outcomes and fit new models. No new participants were recruited.
