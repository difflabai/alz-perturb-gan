# Reproduce the tissue comparison

[Plan saved before joining the profiles](https://github.com/difflabai/alz-perturb-gan/commit/1e57bb6f47cf53217155b98851abb859806dbb59) · [Input checksums](basis.json) · [Treatment and comparator counts](design.csv) · [All directions](results.csv)

Run from this directory with Python 3.11, NumPy 1.26.4, pandas 1.5.3 and openpyxl. The first commands check the archived results without source samples. The full replay checks the inputs before scoring. DATA and WELLS are paths outside version control.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
python -B tissue.py --check
python -B -m unittest test_tissue
python -B ../../build.py --check
```

## Retrieve and score

In DATA, place the [bumetanide counts](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE182nnn/GSE182761/suppl/GSE182761_subread.featureCounts_Bumetanide6H.txt.gz), [sample labels](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE182nnn/GSE182761/matrix/GSE182761_series_matrix.txt.gz), [sildenafil counts](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE254nnn/GSE254742/suppl/GSE254742_raw_counts.xlsx), [sample labels](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE254nnn/GSE254742/matrix/GSE254742_series_matrix.txt.gz) and pinned HGNC table. Match Ensembl gene IDs for the first, Entrez IDs for the second. Require approved unique mappings and average duplicate symbols after normalizing each library. Confirm recorded group order before using the five sildenafil levels. Report each numbered set against its corresponding control, in addition to the contrast of averages. Reuse the two controls within this series without counting them as new cultures. There are no population intervals or treatment-label tests on these data.

The [exposure references](README.md) are earlier estimates of the unbound parent blood peak in µM. They say nothing about free concentration in the brain, cell culture binding or tolerability. An unmatched signal in the other study receives no credit.

For the [HGNC table](https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt) use the 12 December 2026 snapshot, SHA-256 `806c55f9a3527fe220c9d99846677181534529f1231c76e97c015eaa51b96eed`. The live file can change. For the matched plate comparison use the pinned `instances.npz` in WELLS from the [individual-well replay](../individual_wells/REPLAY.md) with the same repository environment variables. Match drug, concentration, plate and wells, and check the measured and generated scores against the archived table.

```sh
set -e
python -B tissue.py --data "$DATA" --check
python -B plate_transfer.py "$WELLS" --check
```

## Interpretation

* The [original screen](../repurpose/PROTOCOL.md) supplied the fixed measured and separate ParticleGAN directions. This comparison uses saved directions and fits no new model. The drug minus reference contrast is centered across shared genes. A positive score is its negative cosine with the disease or maturation direction. The original drug screen threshold is not calibrated to these samples.
* For each contrast we remove the gene making the largest absolute contribution to the centered numerator, then recenter the remaining genes. Each omission of a person or culture recomputes the mean change without that unit. Leave-one-out ranges do not supply a population interval.
* For studies of independent people, resample whole people 5,000 times and use 10,000 permutations of treatment labels, all with seed 20261217. Preserve pairs in crossover data and change the signs of complete paired differences under the null. Keep secondary checks descriptive. The interval on the cosine describes alignment. The permutation test is on the projection, which preserves the size of the change.
* The [recorded primary decision](decision.json) refers to the original score only. The common plan compares both directions, requires the primary measured projection to pass the permutation threshold and checks both signs under omission. Culture data cannot clear a human comparison. The practical aim is to preserve memory and everyday independence with tolerable harms.
