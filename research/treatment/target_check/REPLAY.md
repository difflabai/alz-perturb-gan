# Verify the protein comparison

We saved the [coverage plan](https://github.com/difflabai/alz-perturb-gan/commit/3167733fc6dc459f3aeb44dc30be79d3db7b5796), [model rules](https://github.com/difflabai/alz-perturb-gan/commit/bb0e170769e33aaa06faa0c2449b534965ce2848), [inputs](https://github.com/difflabai/alz-perturb-gan/commit/cf9bc4ec1b4d81adf459a6adeeafb54bc4f54ea1), [primary predictions and numerical plan](https://github.com/difflabai/alz-perturb-gan/commit/6eb3c8da42c21f079b4e5ab46c1b7923910d941c) and [supplementary predictions](https://github.com/difflabai/alz-perturb-gan/commit/18271f856c495bc329a6c86b324dec4bece492b5) before joining new orders to the existing outcomes. These outcomes had already been reported in [the shared test](../shared_tests/README.md). No new people or experiments enter this comparison.

## Sources

* Use [ChEMBL 37 SQLite](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/chembl_37_sqlite.tar.gz) with archive SHA-256 `33c203740555f96067710cdfc1c3c55d890660e5908ec5cbf5817492c290d281`. See [measurement conventions](https://chembl.gitbook.io/chembl-interface-documentation/frequently-asked-questions/chembl-data-questions) and [the earlier identity checks](../cell_functions/REPLAY.md). Mechanisms, target links, activities, catalogue and mapping data adapted from [ChEMBL 37, EMBL-EBI](https://www.ebi.ac.uk/chembl/) under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The same license applies to adapted data.
* Use [LINCS signature metadata](https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/siginfo_beta.txt) and the three precomputed [SigCom LINCS](https://pmc.ncbi.nlm.nih.gov/articles/PMC9252724/) coefficient matrices fetched by [published.py](published.py). They are public 96-hour summaries. See [the resource](https://pmc.ncbi.nlm.nih.gov/articles/PMC5990023/), [differences between technologies](https://pmc.ncbi.nlm.nih.gov/articles/PMC5726721/) and [the data guide](https://clue.io/connectopedia/guide_to_geo_l1000_data). Check the metadata digest and the matrix sizes and multipart ETags. Allow about 18 GB for the three matrices. No underlying patient data are needed.
* No exact signature IDs matched the coefficient matrices. We used the predeclared unique plate prefix, single well and gene. [Mapping counts](mapping.csv) give matches and exclusions. Do not assume unmatched rows are negative. Use only common measured landmark genes, subtract the mean for each profile, normalize by its length and negate the dot product against each archived disease direction. See [the scoring code](summaries.py) and [the original directions](../repurpose/contrasts.csv.gz).
* [Per-line summaries](lines.csv.gz), [source checks](sources.csv), [per-gene summaries](by_gene.csv) and [drug scores](by_drug.csv) keep the NPC results separate. 3 of the 169 held drugs had a match in that line. A match there is only a sensitivity check. A score for other lines requires two or more such lines within a source. A target with an unsuitable direction is excluded.
* Use the [active parent checks](../active_parent/README.md) and [the original blood values](../parent_levels/current.csv). See [what limits binding estimates](https://pmc.ncbi.nlm.nih.gov/articles/PMC6609267/) and [blood and tissue exposure](https://pubmed.ncbi.nlm.nih.gov/31266753/). A zero in a coverage flag means the requirement was not demonstrated. A blank is an unavailable value. The separate [imatinib calculation](IMATINIB.md) uses the published group summary only.

## Run the checks

Use the [lower concentration environment](../lower_dose/REPLAY.md), Python 3.11, h5py and requests. Use one CPU thread, PyTorch 2.14.1 and [ParticleGAN 0.18.1](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.18.1) with the same unified_v17 recipe. Set DB to the uncompressed database, META to the signature metadata file, and MATRICES to a directory for the public matrices. Run from this directory.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset MKL_CBWR
sha256sum -c --quiet SHA256SUMS
# Optional raw source replay
python -B binding.py "$DB"
python -B consistency.py "$DB"
python -B published.py "$MATRICES"
python -B summaries.py "$META" "$MATRICES"
# The rest uses data in this repository
python -B panel.py
python -B predict.py
python -B predict.py --refit
python -B diagnostic.py
python -B score_links.py
python -B supplement_score.py
python -B fluid.py
python -B -m unittest test_targets
```

The default checks stored files. Use `--write` only to regenerate results in a separate checkout. When regenerating proposals add `--refit`. CPU math, library versions and compression can affect bitwise replay. The report and site build use only saved files.

## Audit the comparisons

We used 162 development drugs from 153 chemical families and 169 held drugs from 151 other families. The earlier 12 views include precomputed network outputs. Training and test sets were disjoint by both family definitions. Only training drugs can contribute an outcome to the new same-action feature. The [neighbors](neighbors.csv) count families, taking medians within a family and averaging across families. The [held data](inputs.csv) exclude measured drug outcomes. The name “Protein measured” refers to the disease direction used to score a protein summary. It is not a measurement of drug activity.

[The lock](lock.json) protects code, proposals, weights, predictions and complete drug orders. [The second lock](extra_lock.json) adds the separate diagnostic. Compare the new results with **all 33 earlier rankings** using the same drugs. The [main results](performance.csv) include separate analyses restricted to 95 drugs with other-line scores and 89 drugs whose directional genes are all absent from training. The [paired differences](contrasts.csv) use 10,000 resamples of whole chemical families. They describe variability of fixed lists. They do not include model selection or correct for multiple comparisons. Errors refer to combined plate scores. A repeat requires the first plate and the rest combined to each beat the fixed cutoff. A growth warning is a separate result.

The original searches left 1 missing comparison. The diagnostic needed 35 higher precision factorizations of a batch. [Original attempts](attempts.csv) · [Repairs](repairs.csv) · [Separate comparisons](completed.csv). This local diagnostic uses a temporary wrapper around one function of the unmodified [ParticleGAN implementation](https://github.com/HyperGAN/ParticleGAN/blob/v0.18.1/particlegan/_unified_v17/prior.py). The original package remains unchanged. See the [numerical rule](NUMERICS.md). Repaired fits are always labeled in addition to retaining the failed primary attempts.
