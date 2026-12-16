# Reproduce the growth and function checks

We published the [search plan](https://github.com/difflabai/alz-perturb-gan/commit/a7c36ac5f2254580249d369709525cb9077dd3d4), then the [assay choices, substances and model picks](https://github.com/difflabai/alz-perturb-gan/commit/fbe13081d3b938310825bf2f93620887eb22b70e) before processing activity values. The [adjacent-level comparison](https://github.com/difflabai/alz-perturb-gan/commit/ba9b3c8844a04b75b6f1db0b6ad99cbb719656eb) was specified after seeing the uniform submitted labels, examples and concentration grid. Exploratory results, including earlier observations, cannot serve as a blind validation. No disease calls were changed.

## Quick check

Run in this directory using Python 3.11, RDKit 2025.09.6, NumPy 1.26.4 and requests. Source processing uses [the earlier chemical matching code](../original_screens/MATERIALS.md).

```sh
set -e
sha256sum -c --quiet SHA256SUMS
python -B assess.py
python -B count_results.py
python -B -m unittest test_growth
python -B ../../build.py --check
python -B ../../test_charts.py
```

## Check against the source files

Get the [ChEMBL 37 SQLite archive](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/chembl_37_sqlite.tar.gz) and the [December 2026 PubChem compound snapshot](https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-InChI-Key.gz) described in [the assay replay](../original_screens/REPLAY.md). Set `DB` to the extracted chembl_37.db, `CID` to the compound gzip and `TMP` to a new scratch directory. The command below fetches [AID 651696](https://pubchem.ncbi.nlm.nih.gov/bioassay/651696) from the [NCBI archive](https://ftp.ncbi.nlm.nih.gov/pubchem/Bioassay/CSV/Data/0651001_0652000.zip).

```sh
python -B catalogue.py "$DB"
python -B design.py "$TMP"
python -B ../original_screens/structures.py "$CID" "$TMP"
python -B design.py "$TMP" --database "$DB"
python -B activities.py "$DB" "$TMP"
```

All commands compare by default. Compressed tables are checked after decompression. To regenerate the analysis outputs in a scratch copy use `--write` for catalogue, the second design call, activities, assess and count_results. A newer upstream snapshot may differ. SHA-256 of the release archive is `33c203740555f96067710cdfc1c3c55d890660e5908ec5cbf5817492c290d281`. The original assay gzip and earlier chemical snapshot are pinned in the code.

## From a search result to a comparison

* [Search descriptions](screen.py) in all 1,970,438 assay records. The broad screen found 13,970 candidate descriptions, including 670 matching at least one of 148 medicines in our list. They include false matches. For example, taurocholate transport is unrelated to tau aggregation. The selected follow-up [descriptions and endpoint choices](design.py) cover 8 medicines in this project. An unselected record is unreviewed, not negative.
* [Assays](assays.csv.gz), [parents](identities.csv.gz) and [links](overlap.csv.gz) give the catalogue inventory. [Selected records](selected.csv) and [activity values](assay_results.csv) retain units, lower or upper bounds, comments, missing values and quality flags. We compare amounts only for identical readouts. A nM value is divided by 1,000 to get µM. For mass concentrations we divide µg/mL times 1,000 by the free molecular weight only where the registered parent itself was tested. These comparisons assume mass as parent. No activity is inferred from a bare assay match, a text label with no magnitude or a cell-free test.
* [Materials](materials.csv) link AID 651696 by substance ID, compound ID, drawn structure and full InChIKey. We matched 15 of the listed substances in ChEMBL by ID, of which 14 matched by structure as well. A conflict leaves the ChEMBL potency unassigned. We used only the verified original submission for the growth endpoint. A sensitivity includes validated salt forms separately. The original ChEMBL activity subset is not a separate experiment or a complete copy. The counting unit in the full library is a submission, not a person or independent replicate.
* The NCATS [protocol and field descriptions](https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/651696/description/JSON) set solvent at 100% and bortezomib at 0%. The library entry for bortezomib (substance 124950705) falls from 111% at the lowest level to about −5% at the highest. A normalized signal can fall outside 0–100%. [Each of 461 submissions](submissions.csv) contributes eleven [readings](series.csv.gz) ordered by concentration. A blank exclusion field is unknown. One means the source excluded the point. We do not skip over a missing point to form a pair. A known failure of one reading to reach the warning criterion rules out a warning for that particular pair. To report no growth warning we must rule out every eligible pair. Results at separate levels are correlated.
* The source’s activity label, potency, phenotype field and raw responses are distinct. The protocol uses activity calls for proliferation inhibitors. The deposited activity column cannot distinguish the compounds in this experiment. Using only the calls would produce a tie. We observed 130 series with adjacent warnings, including 71 among the 189 absent by ID. 83 were unresolved. Including blanks as if no exclusion was reported changes the listed count from 6 to 6. The [single-level and alternate rules](medicines.csv) report different questions.
* Use [reviewed exposure estimates](../active_parent/decisions.csv) where available, and [earlier unbound parent peaks](../parent_levels/current.csv) otherwise. Of the 6 flagged medicines, 0 had a flagged pair in the earlier conservative range, 3 had no such pair in the observed range and 3 were unresolved. For quizartinib the earlier 0.00249 µM figure is an upper estimate for the chosen total concentration. At [99% binding or greater](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=29cdbcfe-497d-4e78-bb7b-2d4acafe8e86), the 140 ng/mL induction peak divided by 560.7 g/mol and multiplied by at most 0.01 gives at most 0.00250 µM for that mean. Other treatment phases differ. We do not infer concentrations in tissue or sustained exposure.
* [Earlier growth panel](../growth_panels/prism.csv) medians are multiplied by 100. Match the closest concentration to the PRISM anchor, check the recorded high end as well for exposure compatibility and retain the actual ranges. At 1.25-fold, 1 of 22 matched readings within those estimates differed across tests. The twofold sensitivity gives 4 of 50. The systems differ in cell type and timing. [Proposed pairs](plans.csv) preserve missing measurements. A near match is not a replicate.
* The [locked predictions](frozen.json) compare the 33 earlier lists on one common drug set. For each comparison cancel identical choices, give exclusive unknowns to one side and then the other. Only bounds entirely above or below zero establish different counts on the observed library. We do not claim a statistically reliable winner. The [alternative using salt forms](methods.csv) has 23 ranked medicines. A new comparison in [the lookup](lookup.csv) requires missing gene evidence and no earlier clear result in the [other two cell searches](../original_screens/medicines.csv), using the salt-inclusive column. It is not a first-ever measurement of the drug.

Assay submissions are from NCATS/NCGC via NCBI PubChem. Catalogue, assay annotations, activity and mapping tables are adapted from [ChEMBL 37, EMBL-EBI](https://www.ebi.ac.uk/chembl/) under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The same license applies to adapted data. Assay descriptions are paraphrased. Refer to the recorded identifiers for individual source reports.
