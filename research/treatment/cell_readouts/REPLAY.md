# Reproduce the cell comparisons

The [measurement plan](https://github.com/difflabai/alz-perturb-gan/commit/6753c279b33fad2a0fcfdfc0156a0d92862eb274) preceded response matching. We then fixed the [control results, sample inventory and amendments](https://github.com/difflabai/alz-perturb-gan/commit/4c8e583204f575530ef5defa079793a003573449). The separate [timing analysis](https://github.com/difflabai/alz-perturb-gan/commit/bcbd851956bea871e205168ba9d8ba357d58cf08) followed the first results. The same-line analysis of warnings and blood review followed that. These data are public and retrospective. Some controls and cell measurements had been seen earlier. The [RNA scores](../repurpose/README.md) already existed. No model was trained on these outcomes.

## Replay from the checked-in measurements

Run from this directory with Python 3.11 and the numerical versions in [requirements](../repurpose/requirements.txt). No download is required. Use NumPy 1.26.4, pandas 1.5.3 and scikit-learn 1.4.2. The display itself uses only the standard library.

```bash
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c SHA256SUMS
for step in compare inventory evaluate time_checks switches report
do
  python "$step.py"
done
python -m unittest test_readings
python ../../build.py --check
```

The scripts compare the checked-in tables by default. The checks compare uncompressed bytes for compressed tables. Append `--write` only to update outputs. The release manifest checks compressed bytes too. The eligibility file [roster.json](roster.json) records the study and frozen inputs.

## Optional check against original records

Start with the [same release and identity checks](../outside_growth/REPLAY.md). Use DuckDB 1.4.3. Get the [invitrodb 4.3 SQL dump](https://clowder.edap-cluster.com/api/files/68c3365ce4b02565fc7cd3f3). Use a new empty folder named by CELL. Adapt the input count guard of the same reader for the 44 preselected endpoints. Use separate cache folders for different analyses.

```bash
set -eo pipefail
export CELL
mkdir -p "$CELL"
printf '%s  %s\n' ee159e1cdd28996f85db13e742700d8d76ef9d5baf31e3b5e00d249899529c7b "$CELL/invitrodb_v4_3.sql.gz" | sha256sum -c -
sed 's/count!=61/count!=44/' ../outside_growth/extract.cpp > "$CELL/scan.cpp"
g++ -O3 -std=c++17 "$CELL/scan.cpp" -o "$CELL/scan"
gzip -dc "$CELL/invitrodb_v4_3.sql.gz" | "$CELL/scan" assays.csv "$CELL/parsed"
python -B source.py --refresh
python -B readings.py
```

[Inventory](inventory.csv) counts every endpoint before linking. [Controls](controls.csv) record source labels and directions. Hours here are the raw archive label. See [TIMES.md](TIMES.md) for corrections. [Samples](roster.csv.gz) keep exclusions. The archive analysis used 394,620 endpoint observations across all sites, 304,137 with raw records. This counts the same well more than once when it reports more than one endpoint. [Per-endpoint hashes](raw.csv) cover the response and its linked identifiers. The release includes all three studies’ inventory to prevent silently changing denominators. [Levels](levels.csv.gz) includes only this project’s drug responses, with identifiers, medians, ranges, counts and quality.

## How to read the files

* [Paired observations](observations.csv.gz) link by medicine key and sample ID, using µM throughout. First and second follow the [plan](PLAN.md). For airway samples, third is protein and fourth is IL-8. For the receptor reporter, third is the gain channel and fourth and fifth are the nearby antagonist and energy tests. For AChE, third and fourth use enzyme with and without liver components. For mitochondria, first is the ratio, second is ATP and third is the red channel. Blanks mean unavailable or inapplicable. [Follow-up](follow.csv) labels the readings behind any apparent primary signal, including a hit by either AChE method.
* [Overview](overview.csv) and [counts](counts.csv) count distinct drugs. [Samples](samples.csv.gz) and [chosen levels](choices.csv.gz) keep repeated drugs in different samples separate. A pair requires both concentrations to differ by a factor of two or more in each assay. A single result can never make a pair. The nearest two means the two highest available levels for each sample under that ceiling. We also check every pair of neighbors. Any positive pair and selected pair are different questions.
* The [per-medicine file](medicines.csv) is based on [identified samples](../parent_levels/current.csv) only. Exclude unresolved material before assigning outcomes. Zero in an observation field means unmeasured. Zero in a result field can only be interpreted alongside coverage. Local means this project’s test and shared means the short mitochondrial check. A flag precedes the paired check. Two means it repeated and support adds a further reading. The decision shown remains the earlier assessment. Floor and ceiling are the original lower and upper blood estimates. New bounds come from the [separate exposure review](../active_parent/levels.csv) only where available, without borrowing a missing active product. Neither study proves the concentration reached a target tissue.
* [Rankings](rankings.csv) compare the existing 33 RNA orders at the first ten and separately after restricting to comparable measurements. For each sample choose the highest concentration and the highest one at most half as large. Prefer exact structure and a sample-specific quality pass, then replication, higher levels and identifier. No response drives that choice. Count both original AChE tests separately from the additional readings. Mitochondrial positives count warnings, not treatment successes. We used the existing ParticleGAN 0.18.1 unified_v17 ranks and the measured replacements. On the selected mitochondrial pair at any level the common sets had 19 of 272, 7 of 105 and 7 of 113 warnings in COPD, bone and memory. The final two generated lists each matched the warning counts of their measured counterparts.
* [Links to gene tests](links.csv) use [repeated plates](../equal_repeats/levels.csv.gz) and the [nearest observed match](overlap.csv.gz) at an identical level and separately within 1.25-fold. Two positive plates plus a clear growth test must coincide with the other signal. In the shared panel the only repeated gene changes near a warning were for colchicine and valrubicin in the bone search. Both had growth problems there. No paired lab result can fill in a missing gene value.
* [Proposals](proposals.csv) compares the two proposed concentrations under each tolerance. Current means among the 32 proposals that still fit updated blood estimates across the three projects. Historical keeps the other 29 under their earlier limits. Of the 32, 13 had a pair within twofold and 12 within 1.25-fold. Nevirapine is the difference. No warning appeared at either matched level. This short assay is already a component of the earlier common panel, so it is not independent support.
* [Timing corrections and scores](TIMES.md) use the original predictions at their fixed levels. We checked the signed labels, medians, exclusions, outcomes, hit counts and errors. The three copies describe one common experiment. These comparisons never add donors or patient observations.
