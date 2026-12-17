# Reproduce the second lab check

**Timing correction, 17 December.** The second lab used several cell health tests with different reading times. [Checking the source records](../cell_readouts/TIMES.md) shows which conclusions still hold. The original archive labels overstated how closely these tests matched.

16 December 2026. See the [decision](README.md) and [combined results](RESULTS.md).

* We committed the [original plan](https://github.com/difflabai/alz-perturb-gan/commit/a336420921456cb6b66fc809d6e02ba749b81b1e) and [scale and control rules](https://github.com/difflabai/alz-perturb-gan/commit/c1a6d3208f11b340dc85ed9f9dc402c172f8cd08) before matching responses to the study drugs. [Identity checks](IDENTITY.md), [predictions and first tens](https://github.com/difflabai/alz-perturb-gan/commit/765b549e2ee625e5bf7fb98138a02552d7d7926e) preceded analysis of those outcomes. These are previously released data. We knew the upstream results and the original data may appear in public pretraining.
* The [same-test analysis](https://github.com/difflabai/alz-perturb-gan/commit/24238457354967123f79104b123a183a221bb147) is a follow-up after seeing results. We knew preliminary coverage. Moving proposed levels is an experimental design exercise. It cannot establish a success rate, a new holdout or clinical efficacy.
* The methods and [frozen list](PREDICTIONS.sha256) preserve failures and unavailable observations. Each of the three repositories has the common assays, samples and predictions. Local outcomes, original growth anchors, blood ranges, selected pairs and medicine coverage depend on the project. The three copies of joint results describe the same data.

## Check from the saved results

In this directory use Python 3.11, NumPy 1.26.4, pandas 1.5.3 and scikit-learn 1.4.2. Use one numerical thread for the paired calculations. By default the scripts compare the exact saved tables and never update them. Gzip files are compared after decompression. The SHA-256 manifests check the distributed archive bytes.

```sh
set -e
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c PREDICTIONS.sha256
sha256sum -c SHA256SUMS
for script in select_tests summarize bridge assess same_cells designs dispatch
do
  python -B "$script.py"
done
python -B -m unittest test_outside
python -B ../../build.py --check
```

For joint checks, set LUNG, BONE and NEURON to the full paths to the [COPD](https://github.com/difflabai/copd-perturb-gan), [osteoporosis](https://github.com/difflabai/osteoporosis-perturb-gan) and [Alzheimer’s](https://github.com/difflabai/alz-perturb-gan) repositories from this round. Check `python -B assess.py --cohorts` and `python -B dispatch.py --joint`. The latter reads each local [next.csv](next.csv). These two steps only need the three saved tables. For the report build use the repository’s usual dependencies including pandoc.

## Replay from the original source

These steps read [invitrodb 4.3](https://www.epa.gov/comptox-tools/exploring-toxcast-data) from the EPA [release](https://clowder.edap-cluster.com/spaces/687e388ce4b02565bc3e28e4). Set CACHE to a separate writable scratch directory. Allow at least 30 GB. Put the following four files there.

* [SQL archive](https://clowder.edap-cluster.com/api/files/68c3365ce4b02565fc7cd3f3) as `invitrodb_v4_3.sql.gz`, 17,651,807,605 bytes.
* [Assay annotations](https://clowder.edap-cluster.com/api/files/68af6bd3e4b02565fc7c3aa8) as `assay_annotations_invitrodb_v4_3_AUG2025.xlsx` and [analytical quality](https://clowder.edap-cluster.com/api/files/68af6bd3e4b02565fc7c3ab8) as `analytical_qc_invitrodb_v4_3_AUG2025.xlsx`.
* [DSSTox December 2025](https://clowder.edap-cluster.com/api/files/69529775e4b0731a616efc4b) as `dsstox.zip`. [registries.py](registries.py) checks all three registry digests.

Use the [pinned Python environment](../repurpose/requirements.txt) and DuckDB 1.4.3. For the optional replay of model inference, follow the [earlier model workflow](../growth_transfer/REPLAY.md) to supply BRIDGE and the three project roots. The feature hashes are checked before use. The script reapplies the recorded weights including the completed ParticleGAN 0.18.1 proposal. It fits the original components only on the earlier development partition and verifies the 1,104 prior predictions at every training fraction for all 42 methods. The two other rankings are uncalibrated comparisons. Inference and selection have no input from the new activity files.

```bash
set -eo pipefail
export CACHE LUNG BONE NEURON BRIDGE
export MKL_CBWR=COMPATIBLE MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
printf '%s  %s\n' ee159e1cdd28996f85db13e742700d8d76ef9d5baf31e3b5e00d249899529c7b "$CACHE/invitrodb_v4_3.sql.gz" | sha256sum -c -
g++ -O3 -std=c++17 extract.cpp -o "$CACHE/extract"
gzip -dc "$CACHE/invitrodb_v4_3.sql.gz" | "$CACHE/extract" assays.csv "$CACHE/parsed"
cp "$CACHE/parsed/chemical.sql" "$CACHE/chemical.sql"
python -B registries.py
python -B scale.py
python -B link.py --refresh
python -B assess.py --cohorts
python -B forecast.py
python -B select_tests.py
sha256sum -c PREDICTIONS.sha256
python -B release.py
python -B summarize.py
```

The extractor scans the pinned text layout without executing SQL. It uses the committed [61 endpoints](assays.csv), then verifies that set independently against annotations. The archived sample, method, chemical and schema inserts are retained. Raw values are written separately under `parsed/values`. For the quality supplement, inspect the archived `sample_legacy` and `spid_map` inserts. The latter gives low confidence to TP0000073B05 in BioSeek. Do not transfer quality passes between sample codes.

## Data guide and limitations

1. **Identity.** [384 of 593](matched.csv) medicines matched 432 substances by verified structure including 109 salt or hydrate records. A parent can have multiple samples. [Samples](samples.csv.gz) and [ledger](ledger.csv.gz) give exact source codes, reason for exclusions, units and counts. The [inventory](inventory.csv) uses the archive’s levels of processing. All 20,308,673 MC3 observations for these endpoints join MC4 through the original identifiers. Only 32 of 61 endpoints have raw well links throughout. Verify identifiers, well type, quality, dose, unchanged raw signal and the transformation when these records exist. MC4 fits never supply a measured response.
2. **Normalization.** See [scale rules](METHODS.md) and [controls](controls.csv). All 42 common endpoints passed the numerical control checks. The discrepancy in the reference label for 1821 still excludes it. Of 453,572 solvent wells in the remaining 41, 15,807 crossed −20 individually. That variability argues against interpreting a single noisy well as an effect. Exclude 2960 from the related panels. [911,764 usable measurements](raw_check.csv) include 378,466 with complete raw links. We verified the linked values against the raw signals and summarized them into [286,520 sample, concentration and endpoint combinations](readings.csv.gz). The raw replay hash covers identifiers, readings and available controls, sorted by MC3 ID.
3. **Unit of analysis.** For the [common panel](panel.csv.gz), summarize sample medians within an endpoint, medians of endpoints within each [cell line](lines.csv.gz), then the median across at least three lines. Require more than a 20-point drop on the native activity scale. Do not pool the [related endpoints](related.csv.gz). Each retains its own cell, duration, measurement type and reference. There are no new patient or donor counts. A measured concentration in a dish may have different binding, exposure duration or distribution than the free blood peak.
4. **Coverage.** [reach.csv.gz](reach.csv.gz) evaluates the original lower and upper limits. [alternative.csv](alternative.csv) checks each group in the subsequent [study review](../source_check/checked.csv). [pairs.csv.gz](pairs.csv.gz) keeps the nearest observations, coverage of both levels, warnings, separation, the closest pair at least twofold apart and whether it fits the original limits. Look for missing or repeated levels before using a pair. [same_tests.csv.gz](same_tests.csv.gz) and [same_cells.csv.gz](same_cells.csv.gz) use identical sample codes and tests within each grouped cell line. The binding-only rows ignore the blood ceiling by design.
5. **New plans.** [menu.csv.gz](menu.csv.gz) includes rejected possibilities. [all_designs.csv](all_designs.csv) covers every open comparison with a positive lower estimate. [matches.csv.gz](matches.csv.gz) joins by plan number. [selected.csv.gz](selected.csv.gz) shows separate selections by tolerance, documentation and inclusion of Sanger. [experiments.csv](experiments.csv) and [shared_lines.csv](shared_lines.csv) give the main result before preferring strict documentation. [next.csv](next.csv) uses strict documentation when available and reports any change in the pair. It includes original proposals, the new Sanger-only records and the earlier methods that selected each drug. [next_lines.csv](next_lines.csv) contains the exact tests used in this version. We also show [other cell measurements](tissue.csv) within twofold. A warning in another cell type deserves review.
6. **Prediction.** Match measured concentrations within twofold, first resolving each external level to its closest PRISM level and then retaining a single external level per PRISM level, ties lower. Retain PRISM median ≥80% and at least 100 lines. In the blood subset require both concentrations to fit the positive lower estimate. The top-ten choice uses the highest remaining level for each parent. All ten are fixed before checking controls. [Score calculations](assess.py) give all levels for a medicine total weight one. [Family differences](paired.csv) use the 2.5th and 97.5th percentiles of 2,000 paired family resamples with seed 16012. The chemical families do not overlap development. Fewer events limit what can be learned about discrimination. None of the probabilities measures clinical safety.
