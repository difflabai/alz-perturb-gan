# Choices locked before extracting the clinical ratio

We used the [registered comparison](PROTOCOL.md) on the 111 eligible chemical structures. Here are the [predictions](forecasts.csv), [top five per method](lists.csv) and [neuron screen projections](candidates.csv). All ratios in those three files are estimates except the measured amyloid screen columns. The input table had 157 rows. Two structures in [Data Sheet 2](https://doi.org/10.3389/fddsv.2024.1360732.s002) conflict with the names printed beside them. We checked the original PDF on pages 4 and 7 before freezing these predictions.

| Label | Printed structure matches | Printed connectivity | Expected connectivity from PubChem |
| --- | --- | --- | --- |
| [Mesoridazine](https://pubchem.ncbi.nlm.nih.gov/compound/4078) | [Methotrexate](https://pubchem.ncbi.nlm.nih.gov/compound/Methotrexate) | FBOZXECLQNJBKD | SLVMESMUVMCQIY |
| [Selegiline](https://pubchem.ncbi.nlm.nih.gov/compound/26757) | [Sertraline](https://pubchem.ncbi.nlm.nih.gov/compound/Sertraline) | VGKDLMBJGBXTGI | MEZLKOACVSPNER |

Each structure duplicates the following row’s connectivity. This identifies a mismatch in the table. It does not establish which molecule was measured or what any earlier model used. We omitted both records and four unresolved research codes. We also excluded one human record, 23 records citing the clinical source and another 16 matching test chemicals. [Every row and exclusion](audit.csv) · [Name lookup snapshot](pubchem.csv)

## Implementation details

Use the geometric mean for the three nearest neighbors with ties broken by chemical key. For the distant sensitivity, remove any animal neighbor with Tanimoto similarity at least 0.60 to any test molecule. Include a sensitivity keeping conflicting structures exactly as printed while still excluding test chemicals. This can reintroduce only the structure in the selegiline row. Combine duplicate structures on the log scale. Fit on 25%, 50% and 75% nested subsamples of training chemicals with 20 fixed permutations each, then compare with the full training set. Evaluate equality at 0.30 as meeting the exploratory exposure threshold. Resample connected components within the evaluation set, keeping every chemical in each sampled component. A constant prediction ties every chemical, so its five slots follow the registered key order and have no biological interpretation.
