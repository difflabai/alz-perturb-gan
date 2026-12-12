# Reconstructing the full expression change in cortical neurons

**Keep a simple measured reference.** At the locked final step, separate ParticleGAN fits had 13.2% higher mean squared error than the strongest baseline across 34,009 genes. On genes outside each fold’s 256-gene panel, error was 7.6% higher. Neither generator passed the [test fixed in advance](RECONSTRUCTION.md). [Losmapimod comparison](../glia/p38/PROTOCOL.md)

## How the models compared

We used 540 donors, 246 controls and 294 Alzheimer’s cases. The three folds share training donors. Each contributor enters a held fold once. These group comparisons measure disease or maturation. Treatment response requires a separate observation.

| Method | All genes, MSE | Outside panel, MSE | Cosine | AUC |
| --- | ---: | ---: | ---: | ---: |
| Direct mean | 0.00010292 | 0.000073732 | 0.882 | 0.713 |
| Direct with shrinkage | 0.00010266 | 0.000072869 | 0.882 | 0.713 |
| Mean in eight components | 0.00010706 | 0.000076948 | 0.876 | 0.706 |
| Components with shrinkage | 0.00010676 | 0.000076540 | 0.876 | 0.706 |
| Zero | 0.00039812 | 0.00025119 | – | 0.500 |
| Conditional generator | 0.00039379 | 0.00024817 | 0.337 | 0.562 |
| Separate generators | 0.00011623 | 0.000078374 | 0.871 | 0.704 |

MSE measures squared error of the group contrast per gene in this study's expression units. Absolute values cannot be compared across tissues. Cosine and AUC use all genes. AUC gives the fraction of held case–reference or late–early pairs ordered by the dot product with the predicted contrast, with half credit for ties. Each metric averages over folds. We compared to the best of five prespecified simple alternatives separately for each set of genes. This is a stringent descriptive comparison on the same folds. It does not validate choosing the best baseline on future cohorts.

The conditional model reproduced just 1.5% of the held contrast magnitude on average. The separate models overestimated it by about 6%. A raw training mean with simple shrinkage had the lowest error.

## What changed in the calculation

A score that maps 256 genes into standardized components is useful for projection. To predict changes in the original gene units we fitted the reverse map, including genes outside that panel, using only training rows. We reconstructed each contrast without rescaling it to unit length. A weak predicted difference therefore stays small. Held subjects never determined the gene list or the mapping. The two model seeds were averaged before scoring. The shrinkage control estimated noise from training donors, including within-person covariance when stages were paired. It kept a fraction between zero and one of the original mean change. See [all folds](recon_folds.csv), [all checkpoints](recon_summary.csv) and [group directions](recon_vectors.csv.gz).

## Replay

Use the PsychAD slice from the [donor analysis](README.md). Use the [pinned environment](../requirements.txt) including ParticleGAN 0.18.0 and the ALZ Unified v17 settings. The code checks the training hashes and replays both types of generator. The default verifies the released tables. Add `--write` to regenerate them.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B reconstruct.py /path/to/data
python -B -m unittest test_reconstruct
```
