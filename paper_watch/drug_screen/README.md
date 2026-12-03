# What we learned by training on a human Alzheimer’s drug screen

An independent 1,258-drug screen identified repeated amyloid responses and a chemical-neighbor ranking that enriched for real held-out hits. A separate branch-growth assay changed how we interpret the atorvastatin result. [Current discovery writeup and ranked possibilities](DISCOVERY.md)

**Use the first lab measurement to choose which drugs to retest. Keep the simple rule as the benchmark.** A neural network given only chemical structure found one repeat hit in 50 picks. Once a first measurement was available, a small trained regression found 18 positives in the second measurement. Its advantage over the simple rule changed direction when we swapped replicates. Neither model qualified a drug for treatment or for a claim of neuronal protection.

We subsequently used the frozen network to score 401 marketed oral drugs absent from training. None cleared both predicted cutoffs. The new analysis also identifies the four marketed drugs that passed the original measured assay. [Ranked drug names and follow-up measurements](market/README.md)

## Training on unseen chemical families

The screen measured a form of tau and an ATP-based viability signal twice in neurons derived from a person with familial Alzheimer’s disease, at nominal 5 µM for five days. A repeat hit lowered the phosphorylated-to-total tau ratio (Z < −2) and cleared the ATP cutoff (Z ≥ −1) in **both** replicates. Of 1,684 source rows, 11 lacked assay values, 16 had invalid registry numbers, 44 lacked a unique PubChem structure and 59 lacked a single organic parent under the mapping rules. We combined 38 duplicate entries. The resulting **1,516 parent structures included 13 of the 15 original hit rows**. Drug names or a registry entry alone cannot authenticate the contents of a library vial. [Primary study](https://pubmed.ncbi.nlm.nih.gov/30686764/) · [Full primary screen](https://ars.els-cdn.com/content/image/1-s2.0-S1934590918306039-mmc2.xlsx) · [Identity snapshot](pubchem.csv)

We froze the comparison before fitting. Molecules sharing a scaffold, connectivity or a close fingerprint match stayed together. The 805 chemical groups filled five held-out folds. The largest group contained 218 compounds. The maximum similarity across folds was 0.649, below the 0.65 boundary. Each fit excluded both assay replicates of every test compound. We trained three neural networks per fold and averaged their predictions. Each method selected ten drugs in each fold. [Protocol](PROTOCOL.md) · [Every held-out score](results/held_out_predictions.csv)

| Structure-only method | Repeat hits in 50 picks | Average precision |
| --- | ---: | ---: |
| Neural network ensemble | 1 | 0.021 |
| Five chemical neighbors | 1 | 0.032 |
| Ridge regression | 2 | 0.023 |
| Random picks within folds | 0.43 expected | 0.009 overall prevalence |

The network’s one-sided probability of selecting at least one hit under random draws was 0.35. Its shortlist precision was 2% (conditional chemical-group bootstrap interval 0–7.0%). Nine of its picks consistently lowered tau, while only one of those nine cleared viability twice. The network's mean-tau and mean-viability rank correlations were 0.158 and 0.087. The experiment missed its prespecified advancement criteria. We retained the three full-data neural fits as a reproducible research checkpoint. [Fit results and uncertainty](results/results.json) · [Network weights](results/network.npz)

## Training to choose repeat assays

A different decision becomes possible once a lab has already measured a drug. We fit logistic regression on first-replicate tau, viability and the weaker margin to their two cutoffs, using the same held-out chemical families. The table counts how many of 50 selected compounds passed both measurements **in the other replicate**. The forward regression recovered 18 of 38 eligible positives from 50 repeats. Thirteen of those 18 passed in both replicates. Swapping the role of the replicates was an exploratory sensitivity check.

| Rule for spending 50 repeat assays | First predicts second | Second predicts first |
| --- | ---: | ---: |
| Trained retest regression | 18 | 15 |
| Simple rule using the weaker of the two measured margins | 12 | 16 |
| Rank by measured tau alone | 14 | 8 |
| Structure-only network | 1 | 3 |
| Random selection within folds | 1.25 expected | 1.72 expected |

The estimated gain over the simple margin was six successes per 50 in the forward direction (paired chemical-group bootstrap interval +2.1 to +10.3) and minus one in reverse (−4.6 to +2.2). These intervals describe the held-out shortlists conditional on the fits. The two comparisons reuse the same experiments. [Forward results](results/retest.json) · [Reverse results](results/retest_reverse.json) · [Retest protocol](RETEST.md)

The authors also published later confirmation measurements for 96 selected tau hits. Eighty parent compounds could be matched to our held-out scores with complete confirmation data. Twenty-five passed the joint rule in both confirmation measurements. Among their top ten, the retest regression, the simple margin and tau alone each found five. The structure-only network found three. The authors selected this table partly on confirmation tau, so it cannot estimate success in the full library. [Confirmation subset](results/confirmation.json) · [Source Table S3](https://ars.els-cdn.com/content/image/1-s2.0-S1934590918306039-mmc3.xlsx)

## What changes a discovery decision

We independently mapped the compound names in Sherman and Bang’s published human-neuron growth and toxicity tables. Of 406 distinct names, 350 resolved to a single organic parent and 119 parents matched our tau panel. The source tables list selected outcomes. An absent compound has unknown morphology evidence in this comparison. [Independent study](https://pubmed.ncbi.nlm.nih.gov/29361516/) · [Matching method](FUNCTIONAL_CHECK.md) · [Dose and effect for each overlap](results/neurite_overlap.csv)

- **Berberine should drop out of a shortlist based on these assays.** It passed the tau and ATP cutoffs in both Alzheimer-neuron measurements at 5 µM. In the independent human-neuron screen, the authors flagged cytotoxic effects at **both 0.5 and 5 µM**. It was the only one of our 13 measured repeat hits that mapped to any of the published outcome lists. The different cell systems and readouts make this a reason to question protection. [Cytotoxicity measurements](https://www.biologists.com/movies/DMM_Movies/DMM031906/TableS2.xlsx)
- **A favorable branch-growth measurement still needs an exposure and harm check.** Three structure-network picks appeared on the growth-promoting list, four on the cytotoxic list and two on the growth-inhibiting list. None of the three growth-promoting picks passed the repeat tau-plus-viability rule. Quetiapine was growth-promoting at nominal 5 µM. An independent study in 22 people treated for schizophrenia measured mean parent drug in cerebrospinal fluid of 29 ng/mL (about 0.076 µM). CSF and nominal culture concentration do not establish free exposure at a neuron. In a randomized trial in institutional care for dementia and agitation, quetiapine was associated with greater cognitive decline than placebo. These findings weigh against advancement for this program. [Growth measurements](https://www.biologists.com/movies/DMM_Movies/DMM031906/TableS3.xlsx) · [Human exposure](https://pubmed.ncbi.nlm.nih.gov/20814316/) · [Clinical trial](https://www.bmj.com/content/330/7496/874)
- **A clinical trial can outweigh a repeated cellular hit.** Simvastatin and atorvastatin both passed the original tau and ATP rule in two replicate measurements. Atorvastatin passed both later confirmation measurements, while simvastatin missed the confirmation rule. Trials in mild-to-moderate Alzheimer’s disease found no benefit on symptom progression over 18 months for simvastatin or significant clinical benefit over 72 weeks for atorvastatin. These trials address treatment at the studied stage. The cell screen provides no basis for a new claim of clinical benefit. [Simvastatin trial](https://pubmed.ncbi.nlm.nih.gov/21795660/) · [Atorvastatin trial](https://pubmed.ncbi.nlm.nih.gov/20200346/)

**Next experiment.** Use measurements from a fresh donor or independently run plate to freeze equal-size retest lists from the simple margin and trained rule. Blind the lab to the rankings. For a treatment-directed panel, require an exposure-supported range, score preservation of neuronal branches and electrical activity alongside cell counts, and include a positive control that rescues a defined injury. The published APOE3 astrocyte coculture provides one such comparator for lipid-induced injury. The two public compound screens here supplied neither that injury-and-rescue experiment nor the electrical measurement. [Human coculture comparator](https://pubmed.ncbi.nlm.nih.gov/41867897/)

## Reuse and reproduce

For a new, comparable measurement, supply a CSV with columns `compound,tau_z,viability_z` that uses the source assay’s control normalization. The following command writes a new CSV sorted by retest score, with separate ranks for the trained regression and the simple margin. The output is a within-assay ranking. Its calibration in other donors or assays is open. The model and the simple rule should travel together. The margin comparator is `min(-2 - tau_z, viability_z + 1)`. [Trained retest coefficients](results/retest_model.json)

```sh
python rank_retests.py measurements.csv ranked_retests.csv
```

Run the commands below from this directory in Python 3.11. The fit used CPU PyTorch, RDKit, scikit-learn, SciPy, NumPy and pandas at the [recorded versions](results/results.json), plus openpyxl and requests. Download the tau workbooks from the two source links above as `mmc2.xlsx` and `mmc3.xlsx`. Save the independent neurite workbooks as `neurite-S2.xlsx`, `neurite-S3.xlsx` and `neurite-S4.xlsx`. The [growth inhibition table](https://www.biologists.com/movies/DMM_Movies/DMM031906/TableS4.xlsx) completes that set. Extraction checks their SHA-256 hashes. The stored PubChem snapshots allow offline reproduction. To refresh the tau registry or external-name snapshot, use `structures.py` with a cache directory or `neurites.py --cache` respectively. A refreshed public registry may change coverage.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python train.py /path/to/mmc2.xlsx pubchem.csv /path/to/new-run
python retest.py /path/to/mmc2.xlsx pubchem.csv /path/to/new-run
python confirmation.py /path/to/mmc3.xlsx pubchem.csv /path/to/new-run
python neurites.py /path/to/neurite-workbooks neurite_pubchem.csv /path/to/new-run
python predict.py results/network.npz 'CCO'
python -m pytest -q test_training.py
```
