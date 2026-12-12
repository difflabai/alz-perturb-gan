# Reproduce the plasticity comparisons

Keep the patient and cell studies separate. The [review rules](PROTOCOL.md) were set before the derived clinical comparisons. Run from this directory with the CPU thread counts, settings, inputs and caches in the [shared RNA replay](https://github.com/difflabai/copd-perturb-gan/blob/research/treatment-focus/research/treatment/mechanisms/REPLAY.md). Use a local `DATA` directory for public deposits. The reader pins the registry posting of [NCT03817684](https://clinicaltrials.gov/study/NCT03817684?tab=results). It stops on a changed posting. The structure loader retrieves the two PubChem records if needed and verifies parent identity.

For GSE193191, put the [supplemental counts](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193191/suppl/GSE193191_Gene_Counts_matrix_all_samples.csv.gz) and [series matrix](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193191/matrix/GSE193191_series_matrix.txt.gz) in `$DATA/pdeair`. Use the same [HGNC complete snapshot](https://github.com/difflabai/copd-perturb-gan/blob/research/treatment-focus/research/treatment/decline/DATA.md) in `$DATA`. The measurement script checks the SHA-256 digest of each file and the order of all nine libraries. Only the six mature cultures enter the comparison.

```sh
python -B picasso.py "$DATA"
python -B cocktail.py "$DATA" --prepare
python -B cocktail.py "$DATA"
python -B stimulation.py "$DATA/pdeair"
python -B -m unittest test_stimulation test_picasso
```

With the pinned CellGemma snapshot and compatible GPU, run `python -B cocktail.py "$DATA" --forward --device cuda:0` to check inference. Default replay reuses the bits and checks that both blanks are identical to the parent study. For first generation add `--write` to the preparation, GPU and forecast commands and commit the resulting hashes before reading the RNA matrix. Add `--write` to the measurement command once to generate outcomes. No per-person trial data are used.

The [sample label permutations](allocations.csv.gz) use 1–3 for the three vehicle cultures and 4–6 for the stimulated cultures. Each column names the three assigned to stimulation. These comparisons share a single culture experiment. Ties at 1e−12 and undefined comparisons do not favor the model. The [per-gene values](genes.csv.gz) decompose the primary centered cosine. The [measured response comparison](observed_check.csv) uses single agents in neural progenitors and does not turn the later mixture into a single-agent study.

For the [later substitution check](SPECIFICITY.md), use `python -B specificity.py "$DATA"` and `python -B -m unittest test_specificity`. The first command rebuilds the original response fits on the same exact training partition with unchanged input hashes. It checks agreement with all six previously saved predictions before testing any substitutions. No additional held response values are read.
