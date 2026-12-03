# Predicting amyloid reductions while retaining cell count

**A model using five chemically similar training compounds found seven joint hits in 50 held-out picks. An identity-sensitive rerun found four and missed the advancement criterion.** Random selection within the same folds would average 0.77. When the same model learned only the amyloid endpoints and ignored the cell count, it found four joint hits in 50. The data came from cultured neurons from one person with familial Alzheimer’s disease at one concentration, 2 µM. These results support testing whether the ranking transfers to fresh measurements. No prospective ingredient has demonstrated the joint effect here, preserved neuronal function or helped patients in this study. [Frozen protocol](PROTOCOL.md) · [Results](results.json)

The cutoff matters. Among 1,168 mapped chemical parents, 114 reduced secreted Aβ42 to at most 80% of the vehicle value and kept the Aβ42/Aβ40 ratio at or below the vehicle value. Only 18 also had at least 90% of the reference surviving-cell count. A lower count can reduce total peptide secretion, but these measurements cannot establish what caused an individual reduction. Even **14 of the 22 DMSO control entries** fell below the count threshold. Their median relative count was 0.879, with a range of 0.719–0.990. None passed the joint criterion. Replicate counts, direct injury measurements and neuronal function would be needed to establish toxicity or protection. [Full source data](../amyloid/primary.csv)

## What ranked well on compounds held out of training?

| Method and outcome used to rank | Joint hits in 50 | Picks below count floor | Amyloid hits falling below count floor | Families with joint hits | Conditional 95% interval for joint precision |
| --- | ---: | ---: | ---: | ---: | --- |
| Five neighbors, amyloid and count | 7 | 24 | 4 | 5 | 3.0–24.6% |
| Five neighbors, amyloid only | 4 | 33 | 7 | 4 | 1.9–15.4% |
| Multivariate ridge, amyloid and count | 3 | 28 | 4 | 3 | 0–12.8% |
| Multivariate ridge, amyloid only | 0 | 33 | 14 | 0 | 0–0% |

The neighbor model’s seven joint hits were distributed 3, 0, 3, 0 and 1 across the five folds. The cell-count-aware model had 14% precision and recovered seven of the 18 joint hits. Its exact tail probability against ten uniform random draws per fold was 0.00000379. The prespecified threshold was 0.025 for two eligible methods. Ridge’s corresponding probability was 0.0382, and its three hits fell below the minimum of five. The probability describes a random shortlist. It does not test the difference between the two trained rankings or account for model refitting on overlapping training sets. The conditional intervals resample chemical families within each fold while holding assignments and fitted predictions fixed. Held-out models share training compounds. [Held-out scores, labels and selections for every parent](held_out.csv)

The five-neighbor score is the similarity-weighted fraction of its five neighbors that met all three criteria. Each model also predicted the continuous endpoints. Their held-out rank correlations for the neighbor model were only 0.064 for Aβ42, 0.003 for the ratio and 0.072 for cell count. The evidence supports enrichment near the top of this particular ranking. Accurate compound-by-compound forecasts of the size of an effect remain unestablished.

## What was held out?

We used 1,174 of the 1,258 pharmaceutical rows. Exact-name PubChem resolution and single-organic-parent standardization excluded 84 rows. Duplicate parents used the highest measured Aβ42 and ratio and the lowest count. The 1,168 parents formed 629 chemical families. Their largest family contained 159 parents. Five folds contained 234, 234, 234, 233 and 233 parents. Shared scaffolds, matching connectivity and close fingerprints stayed together under the original grouping algorithm. Maximum fingerprint similarity across folds was 0.649. Each frozen comparison took ten picks from each withheld fold, with training restricted to the other four. Drug names, indications, trial findings, retest results and market status did not enter the model.

## How much depended on the fold assignment?

After inspecting the original result, we fixed 20 additional balanced assignments of the same chemical families and refit both methods each time. The five-neighbor model found six to eight joint hits per 50, with a median of seven. It met every advancement criterion on 17 of 20 assignments. In the other three, it found six joint hits spread across only two folds. Ranking by amyloid alone found two to six joint hits, with a median of four. Ridge found one to six joint hits, with a median of four, and passed on nine assignments. All 20 runs reused the same cells, exposures and compound labels. [Sensitivity plan](FOLD_CHECK.md) · [Results for all assignments](alternate_folds.csv)

## How handling the drug identities changed the result

Benzalkonium chloride was one of the seven original measured hits. The model encoded a single chain length, whereas FDA classifies the named substance as a mixture. There is no assay-vial analysis that identifies which component produced the measurement. Iproniazid sulfate, cetrimonium bromide, metitepine maleate, dopamine hydrochloride, nialamide and betamipron were the other six library entries selected by the original ranking. These are recorded cell-assay observations. [Register classification](registry_nonchemicals.csv) · [Measured endpoints](held_out.csv)

| Identity rules and fold assignment | Parents | Joint hits in assay | Neighbor joint hits per 50 | Blind joint hits per 50 | Hit families / folds | Neighbor gate | Ridge joint hits per 50 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Original single-parent mapping and folds | 1,168 | 18 | 7 | 4 | 5 / 3 | Pass | 3 |
| Remove benzalkonium, keep original folds | 1,167 | 17 | 5 | 3 | 4 / 3 | Pass | 3 |
| Remove all exact FDA mixtures and polymers, keep original folds | 1,150 | 17 | 5 | 3 | 4 / 3 | Pass | 3 |
| Correct salts, aliases and metal representations, rebuild folds | 1,204 | 19 | 7 | 3 | 5 / 5 | Pass | 5 |
| Same corrected mapping, remove benzalkonium, rebuild folds | 1,203 | 18 | **4** | 2 | **3 / 2** | **Fail** | 1 |
| Same corrected mapping, remove all exact FDA mixtures and polymers, rebuild folds | 1,186 | 18 | 6 | 2 | 5 / 4 | Pass | 1 |

Every analysis retrained both methods and selected ten per fold. Holding the original fold assignments fixed isolates the effect of removing these ingredients from training and evaluation. The rebuilt assignments also change which chemical families share a training set. In the failing rerun the four hits appeared in only two folds, below both the five-hit and three-fold criteria. In the all-mixture corrected panel six of 50 met the joint criterion, compared with two in the amyloid-only shortlist, and 26 versus 35 fell below the cell-count floor. These analyses use the same experiment and are post hoc. They show that the advancement decision depends on compound representation and family assignment. [Fixed original assignments](fixed_identity_folds.json) · [Rebuilt assignments](corrected_identity_results.json)

The audit found no cross-fold matches by full standard InChIKey, connectivity block, stereochemistry-free SMILES or stereo-aware canonical tautomer in the original 1,168. All 15 pairs with matching connectivity stayed together. A broader stereochemistry-free tautomer rule linked norethynodrel and norethindrone across folds. They are distinct positional isomers, and neither met the joint criterion. Keeping all such matches together did not change the pass/fail pattern for the five-neighbor reruns. [Matched original identities](original_identity_pairs.csv) · [Assay-row corrections and unresolved records](revised_assay_identities.csv)

## Prospective screening and the identity audit

The qualifying model was fitted to all 1,168 mapped primary-screen parents. The first pass ranked 490 oral-market parents outside the original single-parent identity mapping. Only 29 had any joint-positive neighbor. The other 461 tied at zero. None of the original top ten cleared all three cutoffs on its predicted **mean measurements**. A high joint-hit vote and favorable mean endpoints are different properties. Neither is a calibrated probability of success.

The initial fifth-ranked ingredient, prochlorperazine maleate, exposed a false claim of novelty. The earlier experiment had already measured prochlorperazine edisylate. At 2 µM its Aβ42, ratio and surviving-cell count were 0.9132, 0.9168 and 0.7904. The prior measurement fails the Aβ42 and count criteria. The edisylate salt supplied a second carbon-containing fragment that the original standardization did not strip. We retained all 490 original scores to make this error auditable. The independent identity review identified 12 prior active ingredients, five related stereochemical exposures and seven poorly represented products. It also set aside six redundant marketed relatives, leaving 460 entries with no identified prior assay under the stated rules. [Revised shortlist and audit](IDENTITIES.md) [Original ranks, continuous predictions and chemical relationships](marketed_predictions.csv) · [Source measurements](../amyloid/primary.csv)

## Reproduce

Run from this directory with the RDKit, NumPy, pandas, SciPy and scikit-learn versions recorded in the machine-readable results. The shared assay modules also import PyTorch, openpyxl and requests. The script verifies the pre-outcome protocol checksum and records input checksums. The two inputs come from the independently extracted primary panel and PubChem snapshot. One BLAS thread keeps the fits deterministic.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python train_model.py --output /tmp/amyloid-model-replay
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python check_folds.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python corrected_identities.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python fixed_identity_folds.py
python -m pytest test_protocol.py
```
