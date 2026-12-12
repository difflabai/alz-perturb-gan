# Five drugs retained neurons. All five missed the supporting-cell test.

**[Follow-up in human neuronal cultures and a seven-person study](p38/README.md)** · The losmapimod result depends on how recovery is measured. Neflamapimod exposure predicted one of two inflammatory markers robustly in this small sample. [Two questions for investigators](p38/share.md)

**[AZD1981 in two mouse studies and human cells](azd1981/README.md)** · Count changes favored treatment in both mouse comparisons. The measured sizes transferred poorly. In human cells, the challenge changed the direction of both readouts. [Figure and unsent replication questions](azd1981/share.md)

The five largest neuron-count responses from the first culture run repeated in at least two of three later runs. **None of those five** also retained both astrocytes and microglia by our screening rule. Learning from structure and known targets picked two of five that did. A simpler rule using the weakest observed cell-count margin tied it, with higher average precision.

The treatment decision is to keep **losmapimod as a comparison compound** if testing preservation of neurons alongside glia. AZD1981 also passed all three later runs. Neither has a matched unbound human brain exposure and Alzheimer’s functional benefit here. These are findings from [Birkle and colleagues’ rat cerebellar cultures](https://doi.org/10.1016/j.isci.2024.109454), under inflammatory challenge at a single nominal 1 µM. They do not demonstrate neuroprotection in people. They are also a warning against screening on one type of cell alone.

## What survived the new rule

We [specified the test](PROTOCOL.md) and [locked the picks](https://github.com/difflabai/alz-perturb-gan/commit/09472f455c7f730c8762d207f70521b8e9ad5d8b) on the first biological repeat. Published examples and mechanisms were known. There were 227 compounds. We compared 217 with unambiguous chemistry, including 186 new parent connectivities for the tau model and 31 evaluated using archived held-family predictions. Two ChEMBL IDs did not resolve and eight shared connectivity without exact parent identity. We kept their direct observations.

In each repeat we required at least 30% of the challenge-related neuron count gap to be prevented, with at least 90% of reference neurons retained without challenge. Both astrocytes and microglia had to remain at or above 80% of unchallenged vehicle counts in each condition. This may exclude drugs that reduce inflammatory expansion. Counts by themselves cannot tell us that the remaining cells function normally. No pretreatment deficit was measured. A repeat can meet the rule even if counts exceed the unchallenged reference.

| Compound | Later runs passing all criteria | Median fraction of neuron loss prevented | Runs still passing after dropping each paired plate in turn |
| --- | ---: | ---: | ---: |
| Losmapimod | 3/3 | 72% | 2 |
| AZD1981 | 3/3 | 55% | 2 |
| Neflamapimod | 2/3 | 59% | 1 |
| L-838417 | 2/3 | 93% | 0 |
| CHEMBL3634312 | 2/3 | 41% | 0 |
| Saxagliptin | 2/3 | 40% | 1 |
| Alfuzosin | 2/3 | 74% | 0 |
| Medroxyprogesterone acetate | 2/3 | 87% | 2 |

All eight still qualified when requiring the neuron advantage under challenge to exceed the unchallenged advantage by 30% of the gap. Tightening both glial thresholds to 90% left only losmapimod and neflamapimod. These plate and threshold changes are exploratory. The neuron-only rule confirmed 28 of 227. The positive control BAY61 retained neurons in each run but missed the joint count criterion each time. Vehicle neuron loss under challenge averaged 81% to 95% by repeat. This is a severe injury assay.

[All compounds](confirmation.csv) · [Three reserved repeats](replicates.csv) · [First repeat](first.csv) · [Sensitivity to individual plates and thresholds](stability.csv)

## How the seven rankings compared

| Rule | Neuron-only confirmations in five | Joint confirmations in five | Joint average precision |
| --- | ---: | ---: | ---: |
| First neuron response | 5 | 0 | 0.150 |
| First weakest margin | 4 | 2 | 0.437 |
| Three saved tau and ATP networks | 0 | 0 | 0.083 |
| MAPK14 annotation | 3 | 2 | 0.153 |
| Structure regression | 5 | 2 | 0.392 |
| Target regression | 5 | 2 | 0.373 |
| Equal kernel mixture | 5 | 2 | 0.368 |

The mixture selected L-838417 and medroxyprogesterone acetate among its five. Its average precision gain was +0.217 [0.023, 0.445] against neuron response alone and −0.070 [−0.334, 0.198] against the weakest margin. These are paired 95% intervals over 10,000 chemical-cluster draws, conditional on the fitted ranks. It failed the criterion for displacing the direct rule. With one, two and three paired technical observations in the 216 compounds with all labels, the mixture averaged 1.33, 2.33 and 2.00 joint hits in five. More wells did not substitute for biological repeats.

We excluded 49 unpaired drug and plate observations from the three later runs and two in the first. Five later drug and repeat combinations had no usable pair. Missing repeats count as failed confirmation. Drug locations varied across repeats. The authors trained a common image classifier across all runs. The smoothing models rank previously measured drugs for retest. There is no unseen-drug generalization claim. The tau and ATP models were trained in a different human system for a different endpoint. Among the oral matches they did put saxagliptin in their first five.

[All seven rankings](forecasts.csv) · [Selected drugs and later results](selected.csv) · [Alternative subsets and intervals](metrics.csv) · [Technical observations](learning.csv)

## What stops translation

Three of the 28 exact matches to the [2 December 2026 US oral ingredient snapshot](../../../paper_watch/drug_screen/market/registry.json) passed in two later runs. The public labels report these **mean total parent plasma peaks**. We converted with the parent molecular mass and compared with the 1,000 nM nominal medium concentration. No free brain or free culture concentration can be inferred from those ratios. The comparison identifies a lower-exposure question. It cannot tell us the minimum effective concentration.

| Oral match | Label example | Mean peak | Culture concentration / peak | Relevant limitation |
| --- | --- | ---: | ---: | --- |
| [Saxagliptin](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=d45fc842-2563-4421-86af-a55b3191e19b) | Single 5 mg oral dose | 76.1 nM | 13× | The active metabolite was not tested as the parent. [Heart failure hospitalization signal](https://www.accessdata.fda.gov/drugsatfda_docs/label/2026/200678s030lbl.pdf#page=8) |
| [Alfuzosin](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=0fb9f3ab-45d1-405e-a14e-4cb4b1a28c55) | Repeated 10 mg extended release, fed | 34.9 nM | 29× | Postural hypotension and syncope risk |
| [Medroxyprogesterone acetate](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=a586be28-96af-4fed-a13f-9b94fd4c7405) | 10 mg oral, day seven | 1.84 nM | 544× | The dementia warning concerns combination with estrogen. It does not estimate the isolated drug’s effect |

[Exposure calculations](exposure.csv). These are label settings, not proposed doses.

Even for the most reproducible compound, a [losmapimod study](https://doi.org/10.1111/bcp.14884) reported a mean total plasma peak of 85 ng/mL in one group, about 222 nM. It measured muscle exposure, leaving brain exposure open. The related p38 inhibitor [neflamapimod](https://pubmed.ncbi.nlm.nih.gov/34044875/) failed its episodic-memory endpoint in mild Alzheimer’s disease. Cross-disease activity also needs its own check. Neither [losmapimod](https://pubmed.ncbi.nlm.nih.gov/24461903/) nor [AZD1981](https://pubmed.ncbi.nlm.nih.gov/23827726/) improved its primary COPD outcomes in these trials. No human brain exposure and functional response pair was established here for AZD1981, L-838417 or CHEMBL3634312.

For a new experiment to change the decision, we would need measured free concentrations spanning the attainable human range and preservation of neuronal and synaptic function without cell loss in independent human cultures. The screen offers no reason to prescribe or raise the dose of any drug.

## Replay

Use the [pinned environment](../requirements.txt) with the [compound table](https://pmc-oa-opendata.s3.amazonaws.com/PMC10973195.1/mmc2.xlsx) and [well table](https://pmc-oa-opendata.s3.amazonaws.com/PMC10973195.1/mmc3.xlsx) in one directory. Both hashes are checked. [ChEMBL structures](chembl.csv) are a fixed extract from the [molecule API](https://www.ebi.ac.uk/chembl/api/data/molecule.json) by the published IDs. [Name and overlap checks](registry.csv) are regenerated locally.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B nominate.py /path/to/files
python -B verify_glia.py /path/to/files
python -B exposure.py /path/to/files
python -B -m unittest test_glia
```

The second command reconstructs all selections before evaluating them. The final two checks cover the exploratory stability and exposure summaries and synthetic tests of pairing, ties, regression and resampling.
