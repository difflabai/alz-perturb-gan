# Reproduce the growth checks

Read the [original plan](PLAN.md) and [amendments](AMENDMENT.md) for the order of the decisions. This is a retrospective comparison. We chose the follow-up analyses after inspecting previous results. No new disease or drug model was fitted. The ParticleGAN and CellGemma tags are the [unchanged top tens](../../rounds/2026-12-15-products/picks.json).

## With the small files in this directory

Use Python 3.11. From this directory run

```sh
sha256sum -c SHA256SUMS
python3 -B panels.py --check
python3 -B -m unittest test_panels
python3 -B ../../build.py --check
python3 -B ../../test_charts.py
```

For the site build use the existing project dependencies including pandoc. To reproduce the joint counts set LUNG, BONE and NEURON to absolute paths to the [COPD](https://github.com/difflabai/copd-perturb-gan), [osteoporosis](https://github.com/difflabai/osteoporosis-perturb-gan) and [Alzheimer’s](https://github.com/difflabai/alz-perturb-gan) repositories containing this analysis, export them and run `python3 -B combined.py`. The three folders carry the same code. This script checks that shared records have identical fields, counts a growth comparison once per drug, source and PRISM concentration, and keeps the disease-specific gene tests separate. A pair can be supported at some concentrations but miss at others.

## From public archives

We used Python 3.11, pandas 1.5.3, NumPy 1.26.4, RDKit 2025.09.6 and unzip with Deflate64. Export LUNG, BONE and NEURON as above, plus these absolute paths. Checksums are in [extract_nci.py](extract_nci.py), [aggregate.py](aggregate.py) and [crosscheck.py](crosscheck.py).

* NCI contains [nsc_smiles.csv](https://wiki.nci.nih.gov/download/attachments/155844992/nsc_smiles.csv?version=12&modificationDate=1791507379500&api=v2), [DOSERESP.zip](https://wiki.nci.nih.gov/download/attachments/147193864/DOSERESP.zip?version=21&modificationDate=1791427380930&api=v2) and [HTS384_DOSERESP.csv](https://wiki.nci.nih.gov/download/attachments/998965250/HTS384_DOSERESP.csv?version=3&modificationDate=1790099021997&api=v2). These are the archive versions we used. Do not silently substitute newer files.
* PRISM contains [PRISM Repurposing 19Q3, v4](https://doi.org/10.6084/m9.figshare.9393293.v4) files saved by numeric ID, [20237757](https://ndownloader.figshare.com/files/20237757), [20237763](https://ndownloader.figshare.com/files/20237763), [20237769](https://ndownloader.figshare.com/files/20237769) and [20238123](https://ndownloader.figshare.com/files/20238123), plus the [expanded CTRP v2 archive](https://d1hp0ufb0xxisr.cloudfront.net/CTD2/Broad/CTRPv2.0_2015_ctd2_ExpandedDataset.zip) saved as `archive.zip`.
* CACHE contains growth.csv.gz and links.csv.gz from [the original replay](../extended/REPLAY.md). With the frozen cohorts you can rebuild the two files using `python -B recover.py "$CACHE" --growth "$PRISM"` in the COPD extended directory. Use the original dependency paths there.

```sh
set -e
export LUNG BONE NEURON NCI CACHE PRISM
cd "$LUNG/research/treatment/growth_panels"
python -B extract_nci.py "$NCI"
python -B aggregate.py "$NCI" "$CACHE" "$PRISM" --check
python -B crosscheck.py "$NCI" "$PRISM" --check
python -B combined.py
for repo in "$LUNG" "$BONE" "$NEURON"
do
    cd "$repo/research/treatment/growth_panels"
    python -B panels.py --check
done
```

## What the numbers mean

**Identity.** Use the full uncharged parent InChIKey including stereochemistry. Reject ambiguous fragments and named CTRP combinations. See [catalogue.py](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/lincs/catalogue.py). Of 334,951 unique NCI compound numbers, 15,156 had no usable parent. We matched 864 numbers to the combined roster before checking which had measured data. Exact structural matches do not guarantee identical formulation, source material or free drug level. [NCI links](parents.csv) · [CTRP links](ct_drugs.csv)

**Measurements.** The two NCI files use log10 molar levels. Convert to µM as 10 raised to the power (6 + log concentration). Keep molar records from the current 60 cell lines by panel, cell number and name. Of 24,698,421 older records, 948,314 matched the chemicals, 947,329 used molar units and 898,137 remained after the cell check. Of 446,805 newer records, 45,800 matched. Collapse repeats by their median within each line, then take the median across lines. Compare percent of treated signal relative to untreated (PTC) separately from net growth adjusted for starting cell count (GIPRCNT). A decrease can reflect slower growth, cell loss or measurement differences. An 80% cut is a screening convention. The [48-hour](https://dctd.cancer.gov/drug-discovery-development/assays/high-throughput-screening-services/nci60/nci-60-methodology.pdf) and [72-hour](https://dctd.cancer.gov/drug-discovery-development/assays/high-throughput-screening-services/nci60/screening-methodology.pdf) assays measure different signals. [NCI data](nci.csv)

**Other screens.** Keep 770 of 907 CTRP experiments matched to their reference cell by genetic fingerprint. There was one post-quality-control record per experiment, compound ID and measured concentration. The 6,171,005 records yielded 691,281 observations on the combined roster. Use 100 times the reported fraction. For PRISM use 100 times two raised to the log2 fold change, after collapsing log-scale repeats per cell. Keep the preferred MTS010 repeat where available as recommended by the data provider. Compare earlier runs separately, matching nominal levels within 0.1% to the eight-level grid. Of 401 shared drug levels, 398 had usable medians in both runs. These sources are not independent replications in patients. [CTRP](ctrp.csv) · [Preferred PRISM](prism.csv) · [Earlier PRISM](earlier.csv)

**Agreement.** Compare the nearest eligible panel concentration to the PRISM grid within a factor of two. Prefer the lower level on a tie. Repeat at √2 and at the same nominal level. Require at least 30 lines per NCI metric, 100 for PRISM and CTRP. Compare PRISM with PTC, net growth and a flag on either NCI metric. The baseline calls every PRISM measurement at or above 80%. Agreement averages levels within a drug, then drugs. Counts give each matched level one vote. A source level can be the closest to more than one PRISM level. These are descriptive checks with overlapping data. For the matched-cell sensitivity, normalize line names and use only unique matches passing the PRISM identity check. Names do not establish identical cultures. Removing negative PTC values and 999 net values did not change the panel warning on any benchmark match. [Name matches](cells.csv) · [Common lines](shared.csv) · [All matches](match.csv) · [Benchmarks](benchmark.csv)

**Planning.** Keep each prior pair, including hypothetical pairs from the binding review, apart. A screen covers both levels only with two different readings. The conservative check flags any eligible reading below 80% within twofold, including another run or a nearby level that was not the closest. Lung checks also require A549. In CTRP the bone check also requires THP1. Consider warnings on each available endpoint even when another is missing. For a new plan require two measured concentrations on one external panel with no such warning, both at or below the lowest estimated free peak and at or below 10 µM. They must be at least twofold apart and more than 1.1-fold away from any existing gene test. Both would have to be selected by the original highest-then-half rule at every relevant boundary. Choose highest first, lower second, then source name. Check other blood studies on that chosen pair. This does not exclude every possible lower pair. The half-peak column tests the upper concentration only. These are lab concentrations only.

**Audit trail.** [Old pairs](pairs.csv) and [their observations](observations.csv) use the closest match. [All warnings](warnings.csv) also shows other nearby levels. [Options](options.csv) inventories available two-level combinations before review. [Chosen pairs](candidate_pairs.csv) include exclusions. [Proposed](proposed.csv) and [measurements](proposed_readings.csv) show the remaining plans and each underlying screen. [Coverage](coverage.csv) also keeps medicines with no data. No calculated result fills a missing observation.
