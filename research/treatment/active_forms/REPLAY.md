# Verify the active form comparison

The [plan](https://github.com/difflabai/alz-perturb-gan/tree/0dea9cf64d6764bf8b9813ed1cc753257f6ca2a2/research/treatment/active_forms) and [frozen links and blood sources](https://github.com/difflabai/alz-perturb-gan/tree/cf9e32fd5d923201ce8f3d5cfb9d50b3780ac417/research/treatment/active_forms) record the chronology. This is a retrospective check. We had seen historical results, including individual measurements. We selected no new ranking or cutoff.

## Replay with committed files

Use Python 3.11 or later. No training, network calls or third-party packages are necessary to recalculate the comparisons. Run here.

```sh
sha256sum -c --quiet SHA256SUMS
python3 -B measure.py
python3 -B consequences.py
python3 -B -m unittest test_forms
python3 -B ../../build.py --check
```

To regenerate the chemical links too, use RDKit 2025.09.6. Give [forms.py](forms.py) the path to the extracted ChEMBL SQLite file and a directory with both original e-Drug3D files. Files are read locally. Add `--write` to a comparison script only to rebuild its outputs after a deliberate review.

```sh
python3 -B forms.py "$CHEMBL" "$DRUG3D"
```

* The [ChEMBL 37 archive](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/chembl_37_sqlite.tar.gz) has SHA-256 `33c203740555f96067710cdfc1c3c55d890660e5908ec5cbf5817492c290d281`. We adapted molecule, metabolism and hierarchy records from [EMBL-EBI](https://www.ebi.ac.uk/chembl/) under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The same license applies to those adapted data. See the [structure rules and examples](https://pmc.ncbi.nlm.nih.gov/articles/PMC12516679/).
* Dominique Douguet’s [e-Drug3D 2118](https://doi.org/10.5281/zenodo.17063565) supplied further product links and structures. The script verifies the archive and PK file hashes. We retain metabolite entries that the [first direct drug search](../coverage/reference.py) excluded. An undated or metabolite-only entry is ineligible as an originating medicine in this file.
* See [the earlier identity review](../available_peaks/README.md) and [measurements outside the product lists](../wider_plates/README.md). [Chemical matches](links.csv) retain the supplied structure key, active or product ID, source, reviewed name and alternatives. A shared first segment of an InChIKey does not establish the same stereochemistry. A missing structure is unknown. Related compounds or measured products may be reused across multiple medicines. We deduplicate by product within the project when counting molecular tests. Report coverage by starting medicine.

## Which comparison counts?

[Sources](sources.csv) span all three projects. [Samples](samples.csv) retain the applicable groups for this project. A source code identifies a group summary, including a range for some tables with two formulations. The table is a reviewed set of examples, not a complete census of human studies. Peaks and binding may refer to different people. Multiplying a mean total by a free fraction estimates a free peak. It cannot recover an individual's peak. A peak cannot establish duration or tissue exposure. Methods marked as contextual, estimated by another model, missing or bounded only are never used to declare that both levels are in range. Missing binding leaves only a comparison with total drug.

For a mass concentration in ng/mL or µg/L, divide the number by the molecular mass of the **measured form** in g/mol to get micromolar (µM). Multiply mg/L or µg/mL by 1,000 first. Divide pg/mL by 1,000 first. The measured products use neutral masses, independent of the original formulation. We never transfer a blood concentration or gene result across a conversion.

[measure.py](measure.py) checks **3 published levels and 3 levels from the original samples**. Keep approved chemical identities and the earlier rules for [published measurements](../extended/README.md), [individual plates](../individual_wells/README.md) and [ParticleGAN 0.18.1](../current_v17/RELEASE.md). We use the recorded scores for the measured and generated patterns. Both rely on the same observations. No new training or independent donors. [Levels](levels.csv) contains both thresholds and the plate minima and maxima. The tests use a strict greater-than comparison. The original profile threshold and the thresholds for individual samples differ.

Take the highest measurement at or below each free peak and the next highest at most half that level. [All choices](selected.csv) include the lower bound and every level where the chosen pair could change. Check the two measurements throughout each closed exposure range. Group summaries with two measurements in both views can still lack repeats at one level. The original profiles and plate summaries can select different concentrations. Show the availability of two plates at both selected levels separately. A negative check on one level can prevent a pass. It cannot establish a drug is ineffective. A positive gene result also requires usable growth measurements. [All possible ceilings](windows.csv) contain 0 published and 0 plate pairs. Blank fields are missing, and repeated choices do not add observations.

## Did we learn which list to trust?

[consequences.py](consequences.py) preserves the [previous lab result](../parent_levels/current.csv) for every original ingredient. [The source review](parent_sources.csv) identifies the linked group estimates and reasons for two sensitivity checks. [Earlier level checks](checked.csv) keep the parent’s own measurements apart. We bracket the four source means for albendazole. Binding for this drug came from an earlier study at a different concentration. An independent report can invalidate an attempted extrapolation without disproving the original study.

[The full lookup](medicines.csv) records the original list memberships and product evidence. [Coverage](coverage.csv) counts medicines once per list. [All comparisons](comparisons.csv) use each pair of lists once. A known miss contributes zero to both bounds. An incomplete or mixed result can contribute zero or one. Only choices present on exactly one list affect that comparison. We repeat this using the original misses, setting aside the disputed chemical forms, and also setting aside records with lower estimates that could prevent a comparison. These checks ask what depends on earlier assumptions. They cannot assign efficacy or settle a lab question about a different molecule.

A count of two-plate comparisons requires at least one human summary where every possible choice has repeats at each level. It does not require every human study to agree. The chart uses the recorded plate range and count for the displayed levels. [Read the result](README.md).
