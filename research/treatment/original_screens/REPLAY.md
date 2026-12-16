# Reproduce these comparisons

Run from this directory in a checkout of the project. We used Python 3.11, RDKit 2025.09.6, NumPy 1.26.4, scikit-learn 1.4.2 and requests. Reading the report requires none of these. The [plan](PLAN.md), [material decisions](MATERIALS.md), lists and outcomes remain separate.

## Check the archived results

```sh
sha256sum -c --quiet SHA256SUMS
python evaluate.py
python score_lists.py
python follow_up.py
python cross_check.py
python -m unittest test_library
cd ../../..
python research/build.py --check
python research/test_charts.py
```

These checks use the stored [materials](materials.csv) and [original fields](readings.json.gz). The compressed JSON has a header and records for every assay, keyed by the PubChem assay identifier. Join to the material on assay, result tag, substance ID and compound ID. We store the submitted SMILES in the materials file. A blank in the archive stays blank. [Signals](signals.csv) and [curves](curves.csv) are a convenient view of active or follow-up records, including matched negative readings for the same candidates. Use the archive for the complete data.

## Return to the raw sources

See the [individual studies](PLAN.md), [PubChem CSV files](https://ftp.ncbi.nlm.nih.gov/pubchem/Bioassay/CSV/Data/), [structure file](https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-InChI-Key.gz) and [ChEMBL 37 archive](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/chembl_37_sqlite.tar.gz). These are large files. The second check uses an exact copy of the December 2026 PubChem compound file with MD5 `38a978d9cb2cb7f9458524a21380d522`. The ChEMBL release archive has SHA-256 `33c203740555f96067710cdfc1c3c55d890660e5908ec5cbf5817492c290d281`. PubChem can revise deposits and replace its compound file. [Checksums](files.csv) refer to the original compressed CSV members extracted from the ZIP files. Do not silently replace an earlier snapshot with a newer one.

Use `work` as a scratch directory outside the checkout containing the compound file and extracted ChEMBL 37 SQLite file. The `--all` option gets all three libraries for shared processing. It can be omitted from both steps for just this project.

```sh
python obtain.py "$work/assays" --all
python identifiers.py "$work/assays" "$work/ids" --all
python structures.py "$work/CID-InChI-Key.gz" "$work/ids"
test ! -s "$work/ids/unresolved"
python match.py "$work/assays" "$work/ids" "$work/chembl_37.db"
python extract.py "$work/assays"
```

Only `extract.py` needs activity fields to recreate the matched observation archive. The identifier stage discards them. Matching does not depend on assay values. We use the [frozen scores](../repurpose/PROTOCOL.md), [earlier cell overlap](../cell_checks/README.md), [current decisions](../parent_levels/current.csv) and [additional parent measurements](../active_parent/README.md). The latter remain separate. The optional isal package accelerates decompression. Rebuild generated files only on a new branch by adding `--write` to each comparison script that accepts it. The checksum list includes the registered picks. Changing a decision or a list requires a new comparison.

PubChem assay data come from the depositing teams linked in the plan, distributed by NCBI. Parent and form mappings are adapted from [ChEMBL 37, EMBL-EBI](https://www.ebi.ac.uk/chembl/) under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The same license applies to those adapted mappings.

## Read the tables

* [Libraries](libraries.csv) distinguishes all project chemicals, listed medicines and the smaller group with saved predictions. [Overlap](overlap.csv) records matched identifiers, declared prior use, chemical families and selections. No compound gains votes by being submitted twice. A previously named drug can have a different full structure.
* [Results](results.csv) has one row per drug, test and material rule. The broader set includes exact structures and allowed salts. Never add these sets. The original call is separate from the combined decision. The `follow_only` field records additional checks by compound, separately from the early rule. A missing follow-up remains unknown. A passing follow-up for a single form does not resolve other forms. A lack of evidence for health or selectivity does not demonstrate either.
* [Methods](methods.csv) reports both original choices and the ten best-scoring available choices per rule. [Benchmarks](benchmarks.csv) includes the expected confirmed and possible counts under uniform random draws. `lab_calls` for the airway and bone screens is a **post-result sensitivity analysis** accepting the original activity calls despite partial replicate fields. It cannot overturn the planned outcome. In both screens the original files usually had fewer filled fields than their headers allowed.
* [All list comparisons](all_pairs.csv) removes overlapping choices before bounding the possible difference. A shared unknown cancels. Equal bounds settle a difference and include ties. A strictly positive or negative interval establishes a direction. [ParticleGAN comparisons](compared.csv) use two-sided sign swaps of observed family contributions followed by Holm adjustment across displayed comparisons in the project. The swaps condition on what was measured. The bounds make no assumption about the missing labels.
* [Ordering comparisons](rank_pairs.csv) count all unlike-outcome pairs. For each pair, ties receive half credit in ROC area. Average precision uses distinct score thresholds. Unscorable contrasts are blank. We resampled whole chemical families with replacement 3,000 times using seed 20261216 and recomputed the difference in ROC area with the pair multiplicities. The interval uses the 2.5th and 97.5th percentiles of draws retaining both classes. This describes instability of these fixed ranks. It does not account for choosing the screens. The pairs share compounds.
* [Medicine lookup](medicines.csv) counts a clear result once when any required test resolves, including an observed miss. “First” means the earlier cell comparison had no resolved result. Other studies and trials may exist. [Coverage](coverage.json) includes a separate union with the [trial inventory](../paired_trials/README.md). Many trials address other conditions. These numbers describe data coverage only.
* [Human levels](blood.csv) and the [chart](chart.csv) are follow-up checks after seeing the screen. The assumptions are explicit. Free drug in human tissue was not measured here. The formulas convert ng/mL divided by parent molar mass to µM, then multiply by the estimated unbound fraction. Binding bounds stay bounds. No new exposure replaces an earlier decision.
