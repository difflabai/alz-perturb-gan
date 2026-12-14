# Dasatinib led both screens. The exposure check limits the case for Fyn.

**Keep the low-concentration saracatinib experiment ahead of a drug switch.** Dasatinib was the only eligible compound with a reported high-confidence Fyn affinity at or below 10 nM. It also bound Src. The highest sampled spinal-fluid concentration in a small Alzheimer’s study was 1.10 nM, below the 4.7 nM half-maximal concentration in a live-cell Fyn assay. Neither measurement establishes how much Fyn is inhibited at a human synapse. No new drug qualifies for a treatment recommendation.

## What the measurements changed

| Compound | Fyn in lysate, nM | Src in lysate, nM | What limits the finding |
| --- | ---: | ---: | --- |
| Dasatinib | 3.76 | 2.73 | Whole-cell Fyn and Src IC50 values were 4.7 and 14.6 nM |
| Saracatinib | 98.0 | 132.3 | A separate study found a 6.61 nM Kd on purified full-length Fyn and 1.92 nM on the isolated domain |
| TG-100572 | — | 1.34 | No paired Fyn estimate. Src selectivity is unknown |
| Bosutinib | 178.6 | 168.4 | Missed both cutoffs |
| Ponatinib | 36.3 | 367.2 | Tenfold separation between these two proteins, still over the Fyn cutoff |
| Foretinib | — | 27.8 | In live cells the reported Src IC50 exceeded 20,000 nM |
| Ibrutinib | 304.7 | 97.5 | Just inside the Src cutoff, above the Fyn cutoff |
| TAK-901 | 95.3 | 92.0 | Little separation between the two proteins |

These are high-confidence apparent Kd values from [Klaeger et al.](https://doi.org/10.1126/science.aan4368). Dashes indicate no qualifying record. The [paired affinity table](selectivity.csv) also flags XL-228, with a twentyfold ratio and a Fyn value of 23.0 nM. An affinity ratio between two proteins cannot establish kinome selectivity. [Competition curves and fit statistics](displacement.csv) · [Independent full-length Fyn measurements](https://doi.org/10.3390/ijms27031143)

Four compounds matched separate [live-cell NanoBRET curves](https://pmc.ncbi.nlm.nih.gov/articles/PMC12951567/) by structure. Foretinib is a warning about extrapolation. Its Src affinity in a separate cell-free assay was 20 nM, close to the lysate estimate. The cellular curve did not support that inference. These methods measure different properties, with distinct tracer conditions and protein environments. Keep their units and assay types attached. [All eight comparisons](live.csv)

The [five-person Alzheimer’s feasibility study](https://doi.org/10.1038/s41591-023-02543-w) sampled CSF 80–150 minutes after the final administration of oral dasatinib plus quercetin. Four participants had detectable dasatinib. The highest value was 0.536 ng/mL, or 1.098 nM using the [parent molecular mass](https://pubchem.ncbi.nlm.nih.gov/compound/3062316). That is a single sampling window. It cannot rule out other time courses or effects below half-maximal inhibition. The live-cell IC50 was 4.28 times that maximum. The pilot cannot isolate a dasatinib effect or establish clinical benefit. In its oncology use, dasatinib carries [warnings including myelosuppression, bleeding and fluid retention](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=58ce42c6-10bd-4bb4-bf89-eae8ed82c339). No escalation inference is warranted.

For saracatinib, this wide assay spread strengthens the case for asking whether neuronal function is preserved at 2 or 5 nM with measured free exposure and survival. Its [randomized trial](https://pubmed.ncbi.nlm.nih.gov/31329216/) found no significant clinical benefit. For bone, compare the actual human outcomes in the [separate osteoporosis review](https://github.com/difflabai/osteoporosis-perturb-gan/pull/120). Neither binding nor a change in a turnover marker shows fewer fractures.

## What machine learning added

We [specified the comparison](PROTOCOL.md) and [committed all clinical rankings](https://github.com/difflabai/alz-perturb-gan/commit/44ffe9600cd5ba419b35d87bd3e31d816dbc9da1) before inspecting either reserved column. We knew prior pharmacology. The model learned from 1,151 distinct tool-compound parents. We excluded overlapping structures and withheld both FYN and SRC for 225 clinical compounds. The expensive input is the other 251 assayed targets. Only 23 compounds per target had a reported high-confidence measurement. We count missing records as absent from this publication’s hit list. They do not establish inactivity.

| Ranking | Fyn hits in five | Fyn average precision | Src hits in five | Src average precision |
| --- | ---: | ---: | ---: | ---: |
| Nearest documented positive | 0 | 0.004 | 1 | 0.072 |
| Three neighbors | 0 | 0.004 | 1 | 0.189 |
| Structure regression | 0 | 0.038 | 1 | 0.216 |
| LCK alone | 1 | 0.500 | 2 | 0.622 |
| Strongest of four related proteins | 1 | 0.500 | 3 | 0.785 |
| Other targets alone | 1 | 1.000 | 4 | 0.786 |
| **Equal structure and target kernels** | **1** | **1.000** | **4** | **0.856** |

* **Fyn.** The mixture and two simple family rules all captured the single positive. No training drug reached 10 nM. The apparent perfect ranking rests on one known molecule. Without saracatinib and dasatinib no positives remain. The high-confidence case is present in only 6,427 of 10,000 cluster resamples.
* **Src.** The mixture recovered four of six positives. The uniform chance of at least four in five is about 0.00000072. The better comparison is the family rule. The improvement in average precision was 0.071 with a 95% cluster interval of −0.167 to +0.365 across 9,982 valid draws. After removing both prior hypotheses the mixture still recovered four of five available hits, but its average precision fell below the family rule, 0.786 versus 0.826. The extra pick is interesting. It fails our uncertainty requirement.
* **Learning.** With a quarter, half, three quarters and all of training, mean Src hits in five were 3.3, 3.5, 3.6 and 4.0. The Fyn count stayed at one. Including both confidence classes for eligible structures left both hit lists unchanged. A low-confidence ONO-4059 analogue was excluded before scoring because its identity was unresolved.

[Exact selections](picks.csv) · [Learning curves](learning.csv) · [Metrics, continuous errors and sensitivity analyses](metrics.csv) · [Structure and training audit](FORECASTS.md)

## Reproduce

Use the [pinned environment](../requirements.txt). In one directory place the [first tool workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC11062922.1/41589_2023_1459_MOESM2_ESM.xlsx), [second tool workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC11062922.1/41589_2023_1459_MOESM3_ESM.xlsx), [clinical Table S2](https://raw.githubusercontent.com/polinavino/kinase-selectivity-definitions/f8ed970d7df5866b1f4ac45e0ebb73a755b9614d/aan4368_Table_S2.xlsx) and the [compound](https://pmc-oa-opendata.s3.amazonaws.com/PMC12951567.1/jm5c02916_si_002.csv), [Ambit](https://pmc-oa-opendata.s3.amazonaws.com/PMC12951567.1/jm5c02916_si_003.xlsx), [NanoBRET](https://pmc-oa-opendata.s3.amazonaws.com/PMC12951567.1/jm5c02916_si_004.xlsx) and [tracer](https://pmc-oa-opendata.s3.amazonaws.com/PMC12951567.1/jm5c02916_si_005.csv) supplements. Use the original filenames. All seven hashes are checked. The name mappings and exact query template are in [pubchem.csv](pubchem.csv) and [kin_data.py](kin_data.py).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B identity.py /path/to/workbooks
python -B predict.py /path/to/workbooks
python -B assess.py /path/to/workbooks
python -B live.py /path/to/workbooks
python -B -m unittest test_kinases
```

Each analysis verifies the committed outputs by default. The outcome comparison reruns the full and nested forecasts before scoring.
