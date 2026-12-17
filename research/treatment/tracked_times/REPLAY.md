# Check the series and predictions

We committed the [plan](https://github.com/difflabai/alz-perturb-gan/commit/5cb84c7541795287370077304c8b27c04714cb5d) after inspecting timing labels, control rows, overlap and earlier studies. We then recorded the [roster](https://github.com/difflabai/alz-perturb-gan/commit/f3b4d64fac9162169b3175b37495ad6f26927ee4) before opening medicine responses and committed the [frozen predictions](https://github.com/difflabai/alz-perturb-gan/commit/c139a626fc0eed4b3b6268435d03dc34c106a6e9) before scoring the later observations for reserved drugs. The same underlying series and forecasts appear in three projects. Local counts, proposed measurements, blood and gene comparisons vary. The underlying data are public and the comparison is retrospective.

## Check without downloads

Use Python 3.11, NumPy 1.26.4 and pandas 1.5.3 in this directory. For the published page use the existing repository environment with pandoc. Scripts check existing outputs by default. The optional write flag is for rebuilding tables. We check uncompressed bytes for generated tables and SHA-256 for distributed files.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c SHA256SUMS
sha256sum -c PREDICTIONS.sha256
for step in score compare connections report
do
  python -B "$step.py"
done
python -B -m unittest test_times
python -B ../../build.py --check
```

## Optional archive and training replay

Follow the [identity and archive guide](../outside_growth/REPLAY.md) for the public data. EPA points at the folder with the annotated spreadsheets, chemical.sql, DSSTox dump and invitrodb_v4_3.sql.gz. Use a separate new folder named by CELL for the 24 time series endpoints only. The extractor is the original one with its endpoint count guard adjusted. DuckDB 1.4.3 and the [locked numerical environment](../repurpose/requirements.txt) are used for the full replay. LUNG, BONE and NEURON point to the three repositories and BRIDGE to the verified chemical representations as described for the [previous growth models](../growth_transfer/REPLAY.md). Archived CellGemma files and model inputs are checked against their hashes.

```bash
export EPA CELL LUNG BONE NEURON BRIDGE
mkdir -p "$CELL"
printf '%s  %s\n' ee159e1cdd28996f85db13e742700d8d76ef9d5baf31e3b5e00d249899529c7b "$EPA/invitrodb_v4_3.sql.gz" | sha256sum -c -
sed 's/count!=61/count!=24/' ../outside_growth/extract.cpp > "$CELL/scan.cpp"
g++ -O3 -std=c++17 "$CELL/scan.cpp" -o "$CELL/scan"
gzip -dc "$EPA/invitrodb_v4_3.sql.gz" | "$CELL/scan" assays.csv "$CELL/parsed"
python -B register.py
python -B metadata.py --refresh
python -B extract.py
export MKL_CBWR=COMPATIBLE
python -B features.py
for code in hg hf lg lf
do
  for seed in 22 251
  do
    python -B learn.py "$code" "$seed"
  done
done
python -B forecast.py
sha256sum -c PREDICTIONS.sha256
unset MKL_CBWR
python -B extract.py --late
```

The [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5439695/) identifies the measurement times, the relationship of light output to metabolic activity and the membrane signal. The [assay labels](assays.csv) include a generic 24-hour field. The [controls](controls.csv) retain that field as nominal and use endpoint-specific hours. The archived series failed the full control checks at zero, which we omit. A small number of samples have multiple interleaved grids at different actual levels. We used the exact sample and actual level and combined only repeated measurements at that level. Some records have the original wells, others have only a normalized observation. IDs do not verify the same physical well across time. See [the registered measurement rules](METHODS.md).

## Data guide

* [Registry](matched.csv), [sample quality](quality.csv.gz), [IDs](samples.csv.gz), [exclusions](inventory.csv) and [all levels](series.csv.gz) precede the [band selection](representatives.csv.gz). Cell lines and channels in order are HEK293 light (hg), HEK293 fluorescence (hf), HepG2 light (lg), HepG2 fluorescence (lf). Each has its own outcome. GLO measures a metabolic signal, not ATP. Raw sign is kept in [development](development.csv.gz), [early](early.csv.gz) and [late](late.csv.gz). [Early identifiers](early_ids.csv.gz) include all development observations. [Later identifiers](late_ids.csv.gz) cover held drugs only.
* [Readings](readings.csv.gz) use signs where a positive number supports a warning. The labels early and late require both readings in that time window. New requires neither early reading to cross and both late readings to cross. Miss24 also requires no crossing at 24 hours. Both refers to both tests in one cell line at the same level. Pair requires the same channel and line in a single sample at least twofold apart. [All counts](counts.csv), [per-test counts](checks.csv), [late readings](warnings.csv) and [repeated late events](follow.csv) retain the denominators. In the [medicine records](medicines.csv) read the pair and observed columns before interpreting false. Missing coverage is unknown. Floor and ceiling are the original lower and upper estimates. Update and upper use later measurements only where available.
* [Near proposed levels](nearby.csv) includes any observation within twofold of a current proposal and no higher than the current lower blood estimate. [Plans](plans.csv) gives both tolerances. We pick by proximity and quality without looking at the response and retain warnings from other combinations. [Gene links](gene_links.csv.gz) and [growth forecast links](growth_links.csv.gz) include every observed match within 1.25-fold and distinguish identical concentrations. [Summary](links.csv) counts each upstream gene or prediction level once. Overlap does not transfer a positive result between tests.
* [Folds](folds.csv) and [fits](fits.csv) give membership counts. The components files store out-of-family kernel estimates. Banks, chosen weights and search logs give every proposal and failure at each seed. The predictions files contain held scores only. Tune means the first three training folds with separate folds for selection. The other files are 25, 50, 75 and 100 percent of development families. Late targets in [targets.csv.gz](targets.csv.gz) and prediction errors in [scores.csv.gz](scores.csv.gz) are in units divided by 100. Multiply squared errors by 10,000 for squared points. The [contrasts](contrasts.csv.gz) report method minus reference. Negative is better. [Rankings](rankings.csv.gz) keep the tested levels and keys. The later comparison uses the 24-hour observation after the early prediction lock.

[Summary](README.md) · [All three searches](RESULTS.md) · [How the forecasts compared](MODELS.md)
