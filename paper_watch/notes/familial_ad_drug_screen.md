# Do drug effects repeat when we also check cell viability?

Van der Kant and colleagues exposed neurons derived from a person with familial Alzheimer’s disease to a library of 1,684 compounds at 5 µM for five days. They measured the ratio of phosphorylated tau to total tau and an ATP-based cell viability signal in duplicate. These measurements let us ask how often an apparently favorable drug effect survives a repeat. They do not measure neuronal communication, human brain exposure or a change in memory. [Primary study](https://pubmed.ncbi.nlm.nih.gov/30686764/) · [Table S1, full primary screen](https://ars.els-cdn.com/content/image/1-s2.0-S1934590918306039-mmc2.xlsx) · [Table S3, selected confirmed hits](https://ars.els-cdn.com/content/image/1-s2.0-S1934590918306039-mmc3.xlsx)

## What the published rows show

We used the first replicate to select rows and the second to check them. Of 1,684 rows, 1,673 had all four measurements. We used the study’s tau cutoff of Z < −2. For this descriptive comparison, we applied a viability cutoff of Z ≥ −1 **separately in each replicate**. The authors used a viability cutoff on an average in their confirmation analysis. A passing viability score is evidence on one assay in one culture.

| Rule | Pass in replicate one | Of those, also pass in replicate two |
| --- | ---: | ---: |
| Lower tau ratio | 125 | 71 (57%) |
| Lower tau ratio and clear viability cutoff | 60 | 15 (25%) |

Across all 1,673 complete rows, 43 passed the combined rule in replicate two (2.6%). Selecting the 60 using replicate one recovered 15 of those 43. This is a measured-drug baseline using a previous assay result for the same compound. A model asked to predict an entirely unmeasured compound must be evaluated against baselines with the same information available at prediction time.

The secondary table contains 96 compounds selected for passing the tau criterion in both the initial and confirmation screens. Of those, 54 had a four-measurement average viability Z below −1. The remaining 42 cleared that cutoff. The table omits unconfirmed compounds. An absent confirmation measurement is unknown. Counting all absences as failed experiments would distort a whole-library benchmark.

## Training follow-up

The [completed chemical-family holdout](../drug_screen/README.md) trained the proposed structure ranker and a separate model that selects repeat assays after one actual measurement. The linked study includes the saved models, confirmation measurements and independent neurite outcomes.

## First prediction test that these data can support

Use the full primary table for an exploratory retrospective benchmark. Group duplicate chemical identities and close structural analogues before assigning training and test groups. When predicting a held-out compound from molecular or prior biological evidence, withhold **both** of its assay replicates and any features derived from them. Compare the fraction of the fixed-size shortlist passing both assays with random selection and a simple chemical-neighbor ranking on the same splits. Report hit counts, coverage of chemical identities and uncertainty. Assess known exposures separately. A model or literature-based method that has already seen these published hit lists needs a fresh blinded panel for a prospective claim.

A successful tau benchmark would justify a functional experiment. In that experiment, score neuronal structure and electrical function across independent donors and check viability and achievable exposure. For a reversal claim, establish injury before giving the intervention.

## Reproduce the counts

Save Tables S1 and S3 under their publisher filenames in one directory. With Python and `openpyxl` installed, run the following there. Four consecutive columns in S1 contain tau measurements 1 and 2 followed by viability measurements 1 and 2. S3 column C contains average viability.

```python
from hashlib import sha256
from pathlib import Path
from openpyxl import load_workbook

def rows(name, digest, first_data_row):
    path = Path(name)
    assert sha256(path.read_bytes()).hexdigest() == digest
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        return list(workbook.active.iter_rows(min_row=first_data_row, values_only=True))
    finally:
        workbook.close()

primary = rows("mmc2.xlsx", "e25bb0b017425aa4ab087d7f8da90fceb59cbc335bf07545b270b812b79152a1", 4)
secondary = rows("mmc3.xlsx", "110a134f996e7ecff05734b71c51ff47a1c0f9572b77d13c6d2cdcad03b27722", 10)
complete = [row[3:7] for row in primary if None not in row[3:7]]
tau_first = [(b, v, w) for a, b, v, w in complete if a < -2]
both_first = [(b, w) for b, v, w in tau_first if v >= -1]
print(len(primary), len(complete))                              # 1684, 1673
print(len(tau_first), sum(b < -2 for b, v, w in tau_first))     # 125, 71
print(len(both_first), sum(b < -2 and w >= -1 for b, w in both_first))  # 60, 15
print(sum(b < -2 and w >= -1 for a, b, v, w in complete))       # 43
print(len(secondary), sum(row[2] < -1 for row in secondary))    # 96, 54
```
