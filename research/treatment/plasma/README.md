# Which laboratory concentrations need a second look?

**Recheck 13 of 37 matched exposures before using them to argue for a treatment.** Their nominal concentration exceeded ten times the estimated free plasma peak even after tripling that peak, capped at total plasma. A match to circulating drug still leaves tissue exposure and function unresolved. The structure model was too inaccurate to fill the remaining gaps. [Analysis plan](PROTOCOL.md) · [All comparisons and gaps](margins.csv)

## What the comparison changes

| Project | What to keep | What to question |
| --- | --- | --- |
| Alzheimer’s | Retain the study of memantine at 10 nM as a low-exposure comparison. | The functional comparator at 5 µM is 45 times the compiled free peak. It cannot validate a response at 10 nM. The 20.2 nM atorvastatin neurite threshold is 15 times its compiled value. A hazard control in culture cannot establish a patient's risk. |
| COPD | Ask for free exposure at the airway for quercetin, ACY-1083 and compound 21. | The estimated budesonide plasma peak is irrelevant to the local concentration after inhalation. The 1 µM ezetimibe forecast needs a lower-exposure functional comparison. |
| Osteoporosis | A 7 nM parent losartan test is close to the regimen-specific estimate of 6.9 nM. Keep its active metabolite separate. | The 1 µM parent test is 97 times the compiled free peak. A nominal 29 nM raloxifene control is tied to a resorption assay, about 468 times the compiled free peak. Bone deposition and effects on formation require independent checks. |

We use these flags to choose a better comparison, including when the medicine is already used clinically. The ratio does not measure efficacy, safety or how much to give. A culture's free concentration can be much lower than its nominal concentration. Results in cells, including the [glia screen](../glia/README.md), remain observations at the tested exposure.

## Matched concentrations

We [committed predictions](https://github.com/difflabai/alz-perturb-gan/commit/9394aa9) before opening binding and peak measurements from [Sutherland et al., Supplementary Data 2](https://doi.org/10.1038/s41467-023-40064-9). Among 84 unique panel parents, 39 connectivity matches included 33 with matching standardized full identifiers and usable free-peak arithmetic. The [leflunomide label](https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid=acf3efe4-0d70-4718-9c50-789d69ab215d) and [nabumetone label](https://www.dailymed.nlm.nih.gov/dailymed/fda/fdaDrugXsl.cfm?setid=ef7c3da8-797f-4ea9-8999-53509785a0f7&type=display) indicate rapid conversion, leaving little or no circulating parent. We excluded both from the parent comparison. This additional review took place after reading the workbook. Of the remaining 31, 29 had a nominal panel concentration. Dasatinib and vorinostat were included as references only.

| Panel | Drugs | Distinct concentrations by drug | Above 10× total | Above 10× free | Above 10× even after sensitivity check |
| --- | ---: | ---: | ---: | ---: | ---: |
| Alzheimer’s | 7 | 9 | 3 | 5 | 4 |
| COPD | 11 | 11 | 2 | 5 | 4 |
| Bone | 11 | 17 | 3 | 7 | 5 |

We required a unique source match, equality on binding, an independently reported parent peak and free peak consistent with the total times fraction unbound. The workbook lists 940 filled free-peak rows, including copied values. The paper describes 937 drugs. Counting cells and counting drugs are different operations. Our [audit](clinical.csv) starts from rows and retains all exclusions. [Panel counts](panels.csv) · [Source descriptions](DATA.md)

**Regimens matter.** The compilation’s total medroxyprogesterone acetate peak was 87 times the [oral tablet reference](../glia/exposure.csv). For saxagliptin the difference was 5.6-fold. Keep the regimen-specific studies visible and avoid inferring a new oral exposure from a pooled table. [Checks](glia_sources.csv)

## Can we estimate the missing free fraction?

The primary model trained on 1,383 distinct human plasma binding examples after reserving all project and clinical parents. On 966 clinical test parents outside the candidate panels it landed within threefold for **493 (51%)**. A simple logP model got 479. Absolute log error fell with training size (0.598, 0.557, 0.516), but the model missed the accuracy requirement. Most targets were dissimilar to training drugs. Restricting to Tanimoto similarity below 0.5 left 924 parents and 461 within threefold.

| Model | Mean absolute log10 error | Within threefold | Overestimated by >10× | Gain from using ridge, 95% range |
| --- | ---: | ---: | ---: | ---: |
| Training median | 0.747 | 327 | 34 | +0.231 [0.190, 0.271] |
| Three closest structures | 0.734 | 360 | 46 | +0.217 [0.181, 0.251] |
| logP regression | 0.531 | 479 | 31 | +0.015 [−0.018, 0.045] |
| Extremely randomized trees | 0.501 | 489 | 25 | −0.016 [−0.034, 0.002] |
| Kernel ridge | 0.516 | 493 | 28 | Reference |

Ranges resample 690 whole chemical groups 10,000 times and condition on fixed predictions. Training used human assay records while clinical values mix curation sources. Grouping by parent makes the test conservative about chemical overlap but combines stereoisomers. The single-record analysis gave similar results. [Predictions](forecasts.csv) · [Test rows](binding.csv) · [Learning curve and sensitivities](metrics.csv) · [Criteria](qualification.csv)

## Can we trust an individual prediction?

The six known examples below are a separate check on reported unbound fractions. Use the source-specific measurements for context. The threefold errors for quercetin and the losartan metabolite would materially change the comparison. The numbers in [hypotheses.csv](hypotheses.csv) on the other compounds are computational estimates, unsuitable for setting exposure.

| Parent | Reported free | Model |
| --- | ---: | ---: |
| [Losartan](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=9f1c20aa-2028-412d-e053-2995a90a1368) | 1.3% | 0.74% |
| [Active losartan metabolite](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=9f1c20aa-2028-412d-e053-2995a90a1368) | 0.2% | 0.73% |
| [Quercetin](https://pubmed.ncbi.nlm.nih.gov/9530994/) | 0.9% | 3.27% |
| [EC5026, patent assumption](../ephx2/WINDOW.md) | 2.5% | 5.46% |
| [ACY-1083](https://pmc.ncbi.nlm.nih.gov/articles/PMC9555642/) | 23% | 4.67% |
| [KA2507](https://pmc.ncbi.nlm.nih.gov/articles/PMC12057572/) | 56% | 9.07% |

[Reported values, similarity and predictions](anchors.csv) · [Quercetin trial reanalysis](https://github.com/difflabai/copd-perturb-gan/blob/511bdbd/research/treatment/basal/brushing/README.md) · [Functional controls in bone](https://github.com/difflabai/osteoporosis-perturb-gan/pull/120)

## Replay

Use the [source files](DATA.md) and [research environment](../requirements.txt). The three paths are the source folder and the two other repository roots. The first step requests structure columns only. The second verifies the clinical transfer and dose comparisons. Add `--write` only to regenerate outputs.

```sh
python -B forecast.py "$SOURCE" "$COPD" "$BONE"
python -B evaluate.py "$SOURCE"
python -B application.py
python -B -m unittest test_plasma
```
