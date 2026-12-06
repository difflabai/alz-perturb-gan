# Can cancer-cell abundance predict the neuronal count used to select amyloid hits?

Across 830 compounds measured in both screens, a broad cancer-cell suppression rule caught 27 of 504 low neuronal counts and would have discarded one joint amyloid hit. The held-out ALZ v17 forecast did not improve on the development median.

The 90% cell-count floor comes from the original 2 µM amyloid experiment in cortical neurons derived from one familial Alzheimer’s donor. In the reserved set, the primary v17 model flagged 147 of 163 compounds, including 59 of the 66 that met the floor. Its mean absolute log2 error was 0.143, compared with 0.139 for the development median. The paired difference was 0.004 (95% family-resampling interval −0.006 to 0.015). Use the neuronal measurement when deciding which amyloid changes justify a functional retest. [Source neuronal measurements](../../paper_watch/drug_screen/amyloid/README.md) · [Original chemical-neighbor rankings](../../paper_watch/drug_screen/amyloid_model/README.md)

Across all 830 parents measured in both systems, 504 fell below the neuronal count floor. Broad suppression, defined as relative abundance at or below half of vehicle across other-tissue lines, flagged 33. Only 27 of those 33 fell below the neuronal floor, so this rule missed 477 low neuronal counts. It also flagged cetrimonium bromide, one of the 16 matched parents that passed the combined amyloid and neuronal-count criteria. The source assay itself had substantial vehicle-control variation. A low count warrants a matched viability and function measurement before attributing an amyloid shift to treatment. [Complete coverage](coverage.csv) · [Original assay controls](../../paper_watch/drug_screen/amyloid_model/README.md)

The separate prospective screen retained 460 market ingredients, 27 with a joint-positive chemical neighbor. Thirteen of those 27 had an exact parent match and usable primary PRISM coverage, and six had secondary coverage. For the top two, balsalazide and benznidazole, median primary log2 abundance was +0.25 and −0.33. Neither observation establishes neuronal tolerability or brain exposure. Binimetinib measured −0.12 in the primary screen and −1.59 in the hit-enriched secondary screen. Retain that discrepancy when considering a concentration-response retest. [Prospective panel](panel.csv) · [Separate sample-name check](name_records.csv)

## Predicting the held-out measurement

Training used 667 distinct chemical parents. The frozen test used 163 other parents in 110 chemical groups. The comparison file includes paired 95% percentile intervals from resampling those groups. These intervals condition on the existing training set. [Held-out predictions and observations](scored.csv) · [Errors, precision and sensitivity](comparison.csv)

| Method | Mean absolute error, log2 units | True flags | False flags | Missed flags |
| --- | ---: | ---: | ---: | ---: |
| Development median | 0.139 | 97 | 66 | 0 |
| Other-tissue median unchanged | 0.284 | 34 | 16 | 63 |
| Ridge | 0.154 | 68 | 38 | 29 |
| 15 nearest measured inputs | 0.146 | 80 | 54 | 17 |
| ALZ v17 primary | 0.143 | 88 | 59 | 9 |
| ALZ v17 challenger | 0.143 | 88 | 59 | 9 |
| Original five chemical neighbors | 0.172 | 61 | 44 | 36 |

The Broad PRISM study used barcodes to track relative abundance of pooled human cancer cell lines after drug exposure. A lower barcode signal can reflect slower proliferation or cell loss. We used the published replicate-collapsed measurements at exactly 2.5 µM and excluded lines that failed identity checks. The input for each drug was its median response across at least 100 lines outside the target tissue. [Broad study and datasets](https://depmap.org/repurposing/) · [Pinned release](https://doi.org/10.6084/m9.figshare.9393293.v4)

## Reproduction

Each of the four fits uses ParticleGAN 0.16.2, the same Unified v17 primary and challenger settings as the ALZ reference, 3,000 updates and seeds 22 and 251. Each compound contributes one measured pair. The fits estimate their joint distribution, and apply the same local-median readout as the functional-transfer study. Within each seed the two variant settings produced identical generator, critic and prior weights and identical forecasts in this one-condition experiment. The second configuration therefore provides no independent corroboration. [ALZ formulation](../patient_outcomes/formulation.json) · [Checkpoint receipts and development learning curves](fits/) · [Study rules](PROTOCOL.md)

From the repository root in Python 3.11, the following commands verify the release and reproduce the forecasts and scores. The forecast command reads only development measurements, withheld inputs, weights and their receipts. The scoring command joins the outcomes. To regenerate the source-derived CSVs separately, supply a cache directory to the extraction command. It verifies the hashes of the original catalog inputs and the PRISM downloads. [Source manifest](sources.json) · [Complete catalogue coverage](coverage.csv)

```sh
python -m pip install -r research/patient_outcomes/requirements.txt rdkit==2025.9.6
python research/verify_formulation.py --check-pypi
python research/molecular_counterscreen/model.py freeze
python research/molecular_counterscreen/score.py
python research/molecular_counterscreen/extract.py /tmp/prism-19q4 --out /tmp/prism-rebuilt
python research/molecular_counterscreen/names.py /tmp/prism-19q4 --out /tmp/prism-rebuilt/name_records.csv
```

For a fresh fit in a separate checkout, run `model.py fit VARIANT SEED` in this directory for each of the two variants and seeds before running `model.py freeze`.
