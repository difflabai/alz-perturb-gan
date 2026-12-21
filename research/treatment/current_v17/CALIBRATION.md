# Did training on real drug measurements improve the shortlist?

**All 22 positive RNA results came from the same plate.** Five drugs ran on both plates. Using the repeats at 1 µM to estimate how much the plate mattered left only two positive results. Both our combined model and chemistry alone picked four of the original 22 in ten tries. Neither identified a treatment.

![Four of ten selections passed for each method. Our model matched 63% of drug pairs, chemistry 64% and lab repeats 88%.](../../../docs/calibration.svg)

## What is worth following up?

**The plate explains enough of the signal to change the shortlist.** It could reflect differences in cell state, processing or how the drugs were distributed. All 22 passes were on plate two (22 of 36 versus 0 of 21). Five drugs had at least three readings on each plate at 1 µM. Every one scored higher on the second. The available three also did at 10 µM.

![Plate two had 22 of 36 positive results. Using differences at 1 µM left two. Shifting the other way gave plate one nine positives in 21 instead of zero.](../../../docs/calibration-plates.svg)

We estimated a common shift from the five paired differences in RNA after solvent subtraction. Moving plate two onto plate one’s scale left **Torin 2 and Y-27632** positive on average. Neither stayed positive in every well. Moving plate one the other way gave nine new positives. Using the three higher-level repeats instead left zero on plate two or added 18 to plate one. Each comparison changes just one plate. We excluded the drug being tested from its own correction.

Leaving out each of the five drugs in turn, the 1 µM estimate reduced average absolute error along the brain direction from 1.48 to 0.86. Mean squared error across all genes went from 1.21 to 1.24. That is too little evidence to declare one reference correct. The original results stand. [Plan](CALIBRATION_PLATES.md) · [Repeated drugs](calibration/crossovers.csv) · [All reference choices](calibration/shift_summary.csv)

**No pick passed every well.** Cabozantinib and pazopanib ranked 11th and 15th of 21 and missed the average test. Vandetanib led plate two, but both levels exceeded the recorded blood estimate. Rucaparib and erlotinib lost the average signal when controls were split. XL019 kept it on average. None of this shows that neurons work better.

### Resveratrol and two possible leads from the RNA comparison

Resveratrol ranked 16th of 36. Five drugs, including resveratrol, passed every well with the usual solvent reference and the original split reference. We divided the 12 solvent wells between the two levels in all **924** ways. The table counts how often all six treated wells still pointed away from the Alzheimer’s pattern across 16,233 genes.

| Drug | Measured tissue | Compressed tissue | ParticleGAN |
| --- | ---: | ---: | ---: |
| Resveratrol | 719 | 353 | 109 |
| Enzastaurin | 858 | 924 | 924 |
| Dactolisib | 922 | 924 | 924 |

Resveratrol stayed positive on the measured direction when dropping any one solvent control. On the smaller gene panel the all-well result never held. Using only solvent wells to mimic treatment, 500 of 18,480 assignments reached its weakest measured score (+0.00275). Those are just 25 of 924 distinct sets of six wells, each counted 20 ways. They share samples and use fewer controls. This is a noise check. These counts do not give a significance level. [Control plan](CALIBRATION_CONTROLS.md) · [All wells and splits](calibration/controls.csv) · [Solvent comparisons](calibration/control_noise.csv)

In the [Alzheimer’s trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC4626244/), week 52 [Table e-1](https://pmc-oa-opendata.s3.amazonaws.com/PMC4626244.1/supp_WNL.0000000000002035_Tables.pdf#page=1) reports parent resveratrol in spinal fluid at **0.45 ± 0.14 ng/mL** (mean ± SE). At 228.25 g/mol that is about 0.002 µM. The test levels of 1 and 10 µM are about **500 and 5,000 times** that value. Plasma mean and peak were 13 ± 3 and 85 ± 53 ng/mL. Metabolites measured higher. Those are different molecules, and spinal fluid cannot tell us the free concentration in brain tissue. An independent test of the [everyday activity signal](SECOND_GENE.md) matters more than this RNA result.

**Enzastaurin and dactolisib** were the only drugs positive in every control split with both compressed and generated tissue. With shared controls, only the ParticleGAN direction kept all their wells positive under the 1 µM plate adjustment, even leaving out each reference drug. Neither survived the 10 µM adjustment. This makes them useful for investigating disagreement between the methods. Both have serious gaps as treatment leads.

* **Enzastaurin.** A [phase I study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11159132/) reported a geometric mean steady-state peak of 3.23 µM in the 500 mg group. About 95% binding suggests roughly 0.16 µM free in blood. QTc prolongation was dose limiting at a higher dose. In separate imaging data median cell counts were 96% of background at 1.11 µM and 75% at 10 µM.
* **Dactolisib, also called [BEZ235 or RTB101](https://www.guidetopharmacology.org/GRAC/LigandDisplayForward?ligandId=7950).** [Amyloid](https://www.frontiersin.org/journals/pharmacology/articles/10.3389/fphar.2019.01345/full) and [tau](https://pubmed.ncbi.nlm.nih.gov/40712456/) mouse studies give reasons to examine function. The [older adult study summary, page 35](https://cdn.clinicaltrials.gov/large-docs/52/NCT04668352/Prot_000.pdf#page=35) gives a mean plasma peak of 8.373 ng/mL or about 0.018 µM [total drug](https://pubchem.ncbi.nlm.nih.gov/compound/915019-65-7). A [cancer study, Table 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC6394493/) did reach a median total peak of 548 ng/mL (1.17 µM, four people in the 1,000 mg group on day 28). Grade 3 or 4 events affected 18 of 27 people across once-daily groups, counting all causes. A [sponsor report](https://www.sec.gov/Archives/edgar/data/1720580/000156459020010474/torc-10k_20191231.htm) describes detection in spinal fluid. That does not establish a tolerable free brain level of 1 µM. Median cell counts were 51% and 30% at the two imaging levels. All five wells were low at each, with one material lot listed at 85.4% purity.

The next useful result would be preserved neuronal function at independently supported exposure, with survival and the untreated course measured separately. Nothing here demonstrates improved memory, daily independence or recovery.

## Can a model learn to recognize a drug?

We asked two different questions. If we can follow up only ten choices, how many pass the RNA test? And if someone removes the labels on two measurements, can we match each to the right drug? A real repeat can answer the second question, but it already uses a lab result. Guessing gets 50% right.

We used [GSE164788](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164788) with [57 compounds](PREDICTIONS.md) at 1 and 10 µM in the ReNcell VM neural line. We required the average RNA response to point away from the Alzheimer’s pattern at both levels. Each drug stayed on one assigned plate for the main test. The repeat check compares the first well with the remaining wells at each level. These are repeats in one cell line.

| Method | RNA passes in ten | Correct matches |
| --- | ---: | ---: |
| Chemistry + both networks | 4 | 62.5% |
| Chemistry alone | 4 | 63.6% |
| Chemistry + CellGemma on assay controls | 4 | 62.1% |
| Use measured tissue in place of ParticleGAN | 4 | 61.4% |
| Use compressed tissue in place of ParticleGAN | 4 | 61.7% |
| Both networks with assay controls, no fitting | 4 | 65.1% |
| Both networks without assay controls or fitting | 4 | 44.5% |
| Three chemically similar drugs | 3 | 63.5% |
| A second measurement | — | 87.6% |

We matched 1,672 pairs from different chemical families in the same block at the same concentration. The same drug appears in many pairs. We weighted the two blocks equally. Both concentrations have equal weight within a block. The combined model scored **65.2% and 59.8%** in the two blocks. Its difference from chemistry was −1.0 percentage points (95% interval −6.1 to +3.9).

| Training families used | Combined passes | Chemistry passes | Combined matching | Chemistry matching |
| --- | ---: | ---: | ---: | ---: |
| Quarter | 4 | 4 | 53.9% | 54.6% |
| Half | 4 | 4 | 57.1% | 55.5% |
| All | 4 | 4 | 62.5% | 63.6% |

The model and chemistry shared **5 of ten** choices. On the rest, our model found 2 passes and chemistry found 2. The difference in passes per ten was 0 (95% interval −3.2 to +4.0). The [decision rule](CALIBRATION_PLAN.md) required at least two extra passes with support across blocks and alternative inputs. Neither test met its rule. Intervals use 10,000 random weightings of whole chemical families on fixed lists and predictions. They omit uncertainty from fitting, donor choice and other studies.

## What changed and what stayed fixed?

Following [Google’s caution about using one readout across experiments](https://huggingface.co/google/cellgemma-e4b/blob/6212145e0131d3744171739ea5232afc6aaa7c76/README.md#5-choosing-an-expressiondecoder), we learned a small mapping from the existing drug predictions to measured changes across 16,044 genes. [ParticleGAN 0.19.0](LABELS.md) supplied the starting tissue pattern alongside untreated cells from the assay. We subtracted CellGemma’s blank prediction from each drug prediction. The main method gave equal weight to chemical similarity and similarity of those predictions. We fitted a separate ridge regression with the same penalty each time. Both networks stayed fixed.

| Test block | Rows to predict | Training rows in the other block | Training families |
| --- | ---: | ---: | ---: |
| DGE1 | 42 | 64 | 31 |
| DGE2 | 72 | 38 | 19 |

We removed training families related to any test drug, learned on the remaining examples and reversed the roles of the two blocks. We chose five in each. These were known experiments. We [recorded the rules](https://github.com/difflabai/alz-perturb-gan/commit/6599dcb82168f7208be842258ce1a380132106d1) before fitting, then published [all lists](https://github.com/difflabai/alz-perturb-gan/tree/440c77cb1436739d4095ab95d0cebfb3ee692c3e/research/treatment/current_v17/calibration) before scoring them. Any overlap with the networks’ original training data is unknown.

**Separate growth check.** In the [A549 imaging study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10246468/) we matched 46 of 114 tests by full parent structure and nearby level, with at least two image wells. **30** had median counts below 80% of background at 48 hours. We checked [material identifiers](../image_counts/PLAN.md) and used the nearest amount between 0.8 and 1.25 times the test level. Counts in a lung cancer line can reflect slower growth or cell loss. They cannot establish safety or toxicity in the target cells. Missing matches give no reassurance.

## Reproduce the comparison

21 December 2026 · [Plan](CALIBRATION_PLAN.md) · [Split membership](calibration/splits.csv) · [Inputs and structures](calibration/roster.csv) · [All picks](calibration/picks.csv.gz) · [Checks by drug](calibration/labels.csv) · [Results](calibration/summary.csv) · [Matching](calibration/recognition.csv) · [Paired changes](calibration/paired.csv) · [Image levels](calibration/image_matches.csv) · [Decision](calibration/decision.json)

Use the [project packages](../requirements.txt) and the [neural setup](PREDICTIONS.md) with COUNTS and HGNC set to the original files. From this directory, with the original three checkouts available and LUNG, BONE and NEURON pointing at their roots, run

```sh
export PYTHONPATH=..:../trial_effects
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -Bu calibration_fit.py "$COUNTS" "$HGNC" --check
python -Bu calibration_eval.py "$COUNTS" "$HGNC" --check
python -B calibration_images.py --check
python -Bu calibration_controls.py "$COUNTS" "$HGNC" --check
python -Bu calibration_plates.py "$COUNTS" "$HGNC" --check
python -B -W ignore::DeprecationWarning -m unittest test_calibration test_calibration_eval
```

The replay reads the frozen model predictions on CPU. See [numerical checks](calibration/hashes.csv), [model file hashes](calibration/lock.json) and [grading file hashes](calibration/evaluation.json).
