# Which marketed molecules had a genuinely new measurement to make?

Our first screen asked whether a standardized structure appeared in the modeled assay set. **That test missed prior exposures.** For the revised comparison we checked all 490 ranked structures against all 1,258 pharmaceutical rows in the original workbook, including the 84 previously excluded from training. The model’s scores and their original rank order are retained. The comparisons below decide which proposed assays would repeat known chemistry. [Original market scores](marketed_predictions.csv) · [All 490 eligibility decisions](market_identity_audit.csv)

## What was removed?

| Reason | Market entries | Example |
| --- | ---: | --- |
| Corresponding active ingredient already assayed | 12 | Prochlorperazine edisylate supplied the same organic drug as the ranked maleate salt. Its Aβ42 was 0.913, its Aβ42/Aβ40 ratio was 0.917 and its cell count was 0.790. |
| Related stereochemical form or mixture assayed | 5 | Eszopiclone is one enantiomer of zopiclone. We withheld the marketed ingredient but cannot assign the mixture’s result to the isolated enantiomer. |
| The modeled structure poorly represents the product | 7 | Calcium acetate was modeled as acetic acid and ferric maltol as its free ligand. Lithium carbonate and lanthanum carbonate collapsed to one carbonic-acid structure. Conjugated estrogens was represented by a single steroid. FDA also classifies rilzabrutinib as a mixture and benzonatate and colestipol hydrochloride as polymers. All three were withheld. |
| Redundant connectivity within the remaining marketing list | 6 | We retained one entry per connectivity class, which also groups some stereoisomers and isotope variants. This preserves assay slots and does not imply identical pharmacology. |

The 12 confirmed overlaps were prochlorperazine, albuterol, quinidine, terbutaline, propranolol, losartan, griseofulvin, omeprazole, pantoprazole, betaine, hydroxyzine and mefloquine. After removing the first three categories, **466** entries had no identified earlier active or stereo-related measurement. Deduplicating six remaining same-connectivity market relatives produced **460** entries in the revised queue. Among original ranks 1–10, only prochlorperazine was removed. [Reviewed evidence for individual comparisons](reviewed_identity_evidence.csv) · [Evidence linked to raw Kondo values](prior_exposure_evidence.csv)

## First ten in the identity-checked queue

A vote reflects the similarities and joint-hit labels of the nearest five training compounds. The two numeric prediction columns below are neighbor averages. The original hit criterion also requires a predicted or observed Aβ42/Aβ40 ratio ≤1.00, as applicable. No compound in the revised first ten has predicted averages clearing all three thresholds. These are proposed measurements at the original nominal exposure. They have no corresponding Kondo outcome in the source comparison under the audited identities.

| Revised rank | Original rank | Market ingredient | Joint-hit vote | Predicted Aβ42 | Predicted cell count | Direct family link to mapped assay |
| ---: | ---: | --- | ---: | ---: | ---: | --- |
| 1 | 1 | Balsalazide Disodium | 0.258 | 0.933 | 0.941 | No |
| 2 | 2 | Benznidazole | 0.238 | 0.961 | 0.892 | No |
| 3 | 3 | Isocarboxazid | 0.234 | 0.948 | 0.912 | No |
| 4 | 4 | Procarbazine Hydrochloride | 0.222 | 0.914 | 0.825 | Yes |
| 5 | 6 | Erdafitinib | 0.214 | 0.907 | 0.822 | No |
| 6 | 7 | Cenobamate | 0.213 | 1.072 | 0.902 | No |
| 7 | 8 | Fesoterodine Fumarate | 0.209 | 0.951 | 0.835 | Yes |
| 8 | 9 | Encorafenib | 0.208 | 0.775 | 0.766 | No |
| 9 | 10 | Selexipag | 0.199 | 0.841 | 0.872 | No |
| 10 | 11 | Torsemide | 0.199 | 0.924 | 0.864 | No |

The cell count for original third-ranked isocarboxazid, for example, was **predicted** to be 0.912. Its Aβ42 was predicted to be 0.948, far above the 0.80 threshold. For some candidates even the predicted cell count misses 0.90. Each component, shared scaffold, connectivity, maximum similarity and earlier tau-screen membership is available for all entries. [Identity-checked ranked list](identity_checked_market.csv)

## How identities were checked

The comparison also withheld products whose exact FDA substance names all mapped to mixture or polymer records. The register describes the product name, and may differ from a particular lot. [Exact assay and market classifications](registry_nonchemicals.csv)

The comparison used FDA GSRS substance records and exact synonyms, the chemicals 1.5.2 identifier tables, and the frozen PubChem snapshot. We compared standardized organic components, full standard InChIKeys and their connectivity blocks. This recovered salt changes and formulation synonyms that direct whole-parent equality missed. Additional PubChem queries unpacked ambiguous entries and tested reduced names for explicitly labeled salts. Stereochemistry, mixtures and inorganic active substances were reviewed separately. Sharing an acid fragment in two salts does not demonstrate that the active drugs match.

Of the 1,257 distinct assay names, 1,237 had a structure retrievable under the full recorded name across the frozen registry comparison. Alternate names supplied additional evidence for some others. Unresolved aliases and library-vial contents limit any claim that a candidate has never been measured. This comparison concerns the released Kondo dataset. Other assays may already have measured an ingredient, and relatives can differ in exposure and harms. [Registry coverage by source name](registry_coverage.csv) · [Frozen source-file checksums](registry_receipt.json) · [FDA UNII names](https://precision.fda.gov/uniisearch/archive/2026-08-04/UNIIs_20260804.zip) · [FDA UNII substances](https://precision.fda.gov/uniisearch/archive/2026-08-04/UNII_Data_20260804.zip)

Run `python review_market.py` from this directory to replay the reviewed filter with the committed snapshots. To reproduce the registry name/structure search itself, install chemicals 1.5.2 and the recorded RDKit version, place the two FDA archives above in one directory and run `python registry_overlap.py /path/to/archives --output /tmp/registry-replay`. Run `python substance_classes.py /path/to/archives` to regenerate the exact-name mixture and polymer flags. The alternate PubChem query snapshot is available in [alternative_identities.csv](alternative_identities.csv). To refresh it from PubChem, run `python fetch_identity_alternatives.py`. New registry records may change future matches.
