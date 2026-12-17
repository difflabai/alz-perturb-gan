# Reproduce the four-screen comparison

The [plan](https://github.com/difflabai/alz-perturb-gan/commit/2b53c78e46564d06160672e7a4b6a9aca7466111) preceded calculating these effects. We next froze the [details](DETAILS.md), [assignments, cutoffs and lists](https://github.com/difflabai/alz-perturb-gan/commit/6f4f1bba3970ea097bc74011e4e302a8d6bcd9be) before reading effects for listed medicines. This is a retrospective transfer test. All candidate comparisons are at or below 10 µM. The raw summaries include higher levels to permit audit.

## Local audit with committed files

Run here with Python 3.11, pandas 1.5.3, NumPy 1.26.4, SciPy 1.16.0. Keep one numerical thread for these scripts. Digests pin the code, files and compressed outputs, including the raw inputs that must be downloaded separately for a full rerun.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c --quiet INPUT.sha256
sha256sum -c --quiet LOCK.sha256
sha256sum -c --quiet SHA256SUMS
python3 -B summary.py --check
python3 -B lists.py --check
python3 -B lookup.py --check
python3 -B -m unittest test_screens
```

* [Counts by study](archive.csv) cover the entire matched registry before project filters. [Samples](samples.csv.gz) retain chemical holds, failed samples, control counts, plate IDs, gene coverage and producer flags. U2 means bone cancer cells. HEP and T are two liver studies. MCF is the shorter breast cancer study. For T the stock column holds a substance and plate group identifier. It is not a bottle ID. A chemical quality pass requires a matching sample in the separate registry. Unknown is recorded explicitly.
* [Schedule](schedule.csv.gz) has one row per site, sample series and concentration. Join its ID to [pairs](pairs.csv) using h1 and l1 for the first study and h2 and l2 for the second. For a single study only the first two fields apply. Read [flow](flow.csv) by panel, blood rule and earlier status. `lower` uses the conservative estimate, `upper` the high one and `any` ignores blood levels. The studies overlap. Do not add counts. We report held or unusable results separately. A false pass flag with too few plates means no confirmed signal, never evidence of no effect.
* [Calibrators](development.csv) use neither listed drug families nor held drugs. [Cutoffs](cutoffs.csv), [controls](controls.csv.gz) and [gene counts](directions.csv) support the plate comparisons. [Scores](plates.csv.gz) refer to individual plates. In [levels](levels.csv.gz), direct uses the observed disease pattern, separate the ParticleGAN pattern. A usable aggregate needs at least two plates. A pass also requires every usable plate to clear its cutoff. The median and rank checks use separate calibrations. Background checks use the additional smoking or bone directions when present. [Agreement](agreement.csv) includes failures at exact doses and [signals](signals.csv) gives study and plate totals. The Tox21 rows under 0.1 µM are a sensitivity check.
* [Growth records](nearby.csv) show the closest available reading per screen to any direct or generated hit. Within twofold, the [growth panels](../growth_panels/README.md) and [image counts](../image_counts/README.md) flag a signal below 80% of control. The [activity scale](../outside_growth/METHODS.md) separately flags readings below −20 in native units. These comparisons span different cell types and times. They cannot establish toxicity in people. The absence of a warning does not establish safety.
* [Original lists](../../rounds/2026-12-15-products/picks.json) and [matched lists](picks.json) are distinct. The latter use the [same roster](roster.csv) within each panel. In [methods](methods.csv), confirmed and upper bound possible hits in ten. An unmeasured choice is unresolved unless a required test already missed. Spearman correlation uses the whole complete roster in that panel. In [contrasts](contrasts.csv.gz) signs are left minus right. Compare hits per ten and means of the weaker score for fully measured selections. Fixed-denominator family bootstrap intervals use 5,000 resamples. These intervals describe sensitivity to families, without correction for multiple exploratory analyses.

## Full rerun

Use the [source links in the plan](PLAN.md), [107 checksums](ARCHIVES.sha256) and [chemical registry procedure](../outside_growth/REPLAY.md). Set CACHE to its directory with dsstox.zip, the quality spreadsheet and parsed sample and chemical SQL. Set LUNG, BONE and NEURON to checkouts of the COPD, osteoporosis and Alzheimer’s projects for the same round. Set HTTR to a separate scratch directory. Use openpyxl 3.1.5 and RDKit 2025.09.6. For the mirror only use a separate Python with rdata 1.1.0, NumPy 2.2.6 and pandas 2.3.3 as RDATA_PYTHON. No R server or model download is needed.

```sh
python3 -B extract.py "$HTTR" --fetch
"$RDATA_PYTHON" -B mirror.py "$HTTR"
python3 -B extract.py "$HTTR" --workers 4
python3 -B metadata.py "$HTTR"
python3 -B lock.py "$HTTR" --check
python3 -B measure.py "$HTTR" --check
```

Each command without a check flag builds scratch data. The mirror verification compares 22,537 probes per sample after sorting by ID and hashing little-endian signed 32-bit counts. No mirror observations are added. Only the last two commands access calibration and listed outcomes respectively. For the three projects the same scratch folder suffices.
