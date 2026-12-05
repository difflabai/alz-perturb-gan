# Can dendrite rescue predict synapse preservation?

Keep the synapse measurement in the screen. At the published 30% rescue threshold, the primary model missed five of the fifteen positive dose measurements and selected two of the seven negatives. Ridge regression recovered all fifteen positives at the cost of five false positives. The study selected all four held-out drugs for pathway activity, and each reached the threshold at some concentration. These data cannot estimate specificity for selecting compounds from an unselected library.

Thirteen paired doses from three drugs trained the models. Twenty-two paired doses from four other drugs tested them. Each drug receives equal weight in the error calculation, regardless of the number of doses. These are human iPSC neural cultures exposed to soluble amyloid and treatment. The source reports four wells per condition. This experiment measures protection of stained synapses during injury. Longer-term electrical function, independent donors and recovery after a documented deficit remain separate outcomes. [Bassil et al., Figure 5e–g and l–o](https://doi.org/10.1038/s41467-021-25344-6) · [Plotted marker coordinates and ancillary readouts](markers.csv)

## Held-out estimates

| Method | Mean absolute error | True positives | False positives | False negatives |
| --- | ---: | ---: | ---: | ---: |
| Use the proxy directly | 13.460 | 9 | 2 | 6 |
| Development-compound median | 19.573 | 15 | 7 | 0 |
| Ridge regression | 12.407 | 15 | 5 | 0 |
| Unified v17 primary | 12.938 | 10 | 2 | 5 |
| Unified v17 challenger | 12.938 | 10 | 2 | 5 |

Error is measured in percentage points of synapse rescue. Counts are per measured drug and dose. Compared with ridge, the primary model’s error difference was +0.531, with a paired whole-compound bootstrap 95% interval of -2.359 to +3.319. Both frozen models missed the promotion rule. The interval describes variation across only 4 held-out compounds and treats their published assay values as fixed. [Prespecified decision](PROTOCOL.md) · [Per-compound errors](errors_by_compound.csv) · [Ranks, classification and uncertainty](scores.json)

## Which compound merits a retest?

Saracatinib (AZD0530) first crossed 30% for both MAP2 and synapsin at approximately 0.250 µM in the plotted dose series. At 0.080 µM the markers showed about 29% and 27% rescue. The higher point showed about 38% and 37%. In a human phase Ib study, trough CSF ranged from 2.1–8.3 nM in the 100 mg group and 2.5–14.0 nM in the 125 mg group. The first joint hit in culture was about 18 times the highest reported CSF trough. Nominal culture concentration and measured CSF are different compartments. Free drug in the medium, neuronal exposure and time above the active concentration were unmeasured here. [Neural dose series](markers.csv) · [Human CSF study](https://pmc.ncbi.nlm.nih.gov/articles/PMC4396171/)

A 52-week randomized study of 159 people with mild Alzheimer’s found a difference of −0.006 units/year in the primary cerebral glucose metabolism endpoint (95% CI −0.017 to 0.006). Cognitive and daily-function measures showed no significant benefit. Twenty-one participants discontinued active treatment and eleven discontinued placebo. Retire saracatinib from this screen’s repurposing shortlist. Retain it as a laboratory control. The remaining pathway inhibitors have functional signals in these cultures, but this test supplies neither sustained brain exposure nor patient benefit for them. [Randomized phase 2a trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC6646979/)

The source workbook supplies panels i and k. For the seven dose curves we extracted the centers of the colored vector markers in the article PDF. A fitted line contributes no observation. The source labels the neuronal cell-count marker differently in the legend and caption, so the table uses the generic name. Approximate concentrations use the calibrated logarithmic ticks. Run `digitize.py <source_pdf>` with PyMuPDF to recreate the marker table. [Source PDF](https://pmc-oa-opendata.s3.amazonaws.com/PMC8410795.1/PMC8410795.1.pdf) · [Calibration and source checksum](digitize.py)

## Human trial coverage

The disease-and-intervention queries returned zero Alzheimer’s registrations for each of the four held-out pathway inhibitors. For saracatinib they returned both published human studies. The 52-week trial posted average ADCS-ADL changes of −9.49 with the drug and −7.64 with placebo (higher scores indicate better function). ADAS-Cog worsened by 7.26 and 6.14 points, respectively. These patient measurements reinforce the decision to drop saracatinib from the repurposing shortlist. Registration coverage is limited by the aliases and database. A zero count leaves human benefit unknown. [Trial results](https://clinicaltrials.gov/study/NCT02167256?tab=results) · [Peer-reviewed analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC6646979/)

ClinicalTrials.gov search snapshot from December 5, 2026. Counts include database query matches at any recruitment status. The search omits trials indexed only elsewhere or under other names. The saved study rows distinguish registration from posted results. To refresh the snapshot, run `registry.py <output_directory>` with Python. [Exact search terms](registry_queries.json) · [Counts and query URLs](registry_counts.csv) · [Returned studies and endpoints](registry_studies.csv)

## Reproduce the comparison

Each run uses the ALZ Unified v17 adapter and the ParticleGAN 0.16.2 wheel. The two reference transport settings, two seeds, 3,000 updates and separate training and sampling jitter are recorded in the parent attempt. Both settings gave identical functional forecasts at matched seeds in this dataset. Checkpoints record release, input hashes, effective optimizer rates and development error at 300, 1,000 and 3,000 updates. The fit reads development pairs and the reserved proxy only. The scorer alone joins predictions with the reserved measurements. The separate protocol and forecast commits record the order of this retrospective analysis. [Exact formulation](../patient_outcomes/formulation.json) · [Checkpoints](fits) · [ParticleGAN release](https://pypi.org/project/particlegan/0.16.2/)

From the repository root, run these commands in a clean Python 3.11 environment. The second command regenerates the inputs, replays all four checkpoints and scores the predictions. Add `--refit` to retrain from scratch.

```sh
python -m pip install -r research/patient_outcomes/requirements.txt
python research/functional_transfer/reproduce.py
```
