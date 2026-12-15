# Replaying the comparisons

The [study plan](PROTOCOL.md) separates the model benchmark from the independent study. With Python 3.11, [the prior versions](../repurpose/requirements.txt), h5py 3.15.1 and scikit-learn 1.4.2, run the checks in this directory. They do not require a GPU, the external study or the large LINCS archive.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset MKL_CBWR
python -B evaluate_levels.py --check
python -B study.py --check
python -B test_levels.py
```

## Predicting concentrations

Keep MKL_CBWR=COMPATIBLE local to prediction. Evaluation used the default CPU math mode. Exporting it throughout can change the last digits of paired.csv.

Follow the [previous reconstruction](../repurpose/REPLAY.md) for the three project roots, `LINCS`, `BRIDGE`, chemistry and archived CellGemma vectors. `REACH` is [the COPD directory with all three projects’ measured levels](https://github.com/difflabai/copd-perturb-gan/tree/1d151864cdda8391b5b73205556d6a8444cf8142/research/treatment/reach). For a full rebuild, use a scratch checkout and an empty directory `CACHE`. The first command reads the original 36 GB LINCS matrix. Skip the first two commands to fit directly from the masked inputs.

```sh
python -B extract.py "$LINCS" "$BRIDGE" "$CACHE"
python -B prepare.py "$REACH" "$CACHE"
MKL_CBWR=COMPATIBLE python -B predict.py "$BRIDGE"
python -B evaluate_levels.py --check
```

- [Inputs](inputs.csv.gz) retain each exact test concentration and contain lower response labels only for development compounds. We used the original scores at 10 µM and lower responses measured in up to eight other cell types. Other-cell measurements within a factor of 1.25 can be reused for nearby concentrations. An absent response gets a missingness indicator in regression and tree inputs. A missing raw score uses the training mean, and a missing change defaults to zero change. Query rows are exploratory. They require two other cell types at each level, a recorded peak and no target measurement at either level.
- [Components](models.py) use five folds grouped by chemical family. The simple trend is ridge regression on the 10 µM score, log concentration ratio, its square and both interactions. Dose and cross-cell regression and the final stack use training-weighted standardization and a penalty of 10. The tree uses 80 boosting rounds with up to seven leaves. For each chemical or learned representation we add half the mean residual of five neighbors to the trend. Similarities use fingerprints or training-centered cosines. The combined neighbor model averages the six similarities. The extra regression omits the last two components, which use generated profiles.
- [Development results](development.csv.gz) are predictions on the held-out families. [Learning curves](learning.csv) use nested family subsets. The model choice and [ParticleGAN search](predict.py) use only these development errors. The [proposal archive](proposals.csv.gz) stores preferences before softmax. The [release check](../repurpose/release.py) pins ParticleGAN 0.18.1 with the Unified v17 settings. We reused [verified profiles and CellGemma features](../repurpose/REPLAY.md). We refit the prediction rules and the proposal generator separately in each project.
- [Frozen predictions](predictions.csv.gz) and the [shortlists](../../rounds/2026-12-15-levels/picks.json) are hashed in [the freeze](freeze.json). [Scoring](evaluate_levels.py) joins them to the [independent answer file for this exercise](../repurpose/concentrations.csv). [Evaluation rows](evaluation.csv.gz) exclude every query. Error is mean absolute difference in the original centered RNA score, giving each medicine equal weight. We resample families with replacement 2,000 times and use the same draws for all methods. Negative differences favor the first method. Spearman correlations use the individual readings. Concentrations from one drug are related. The interval is descriptive and does not capture all policy or training uncertainty.

## Reconstructing the independent study

[Srivatsan and colleagues](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378) supplied the original sci-Plex 3 measurements. The [scPerturb release](https://zenodo.org/records/10044268) by Peidli and colleagues is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We corrected the gene map, filtered observations, grouped raw counts and derived new scores. Archive the following files under `CACHE`.

- `SrivatsanTrapnell2020_sciplex3.h5ad` as `sci3full.h5ad`, MD5 `d1f51b9f8de35ca07638132539da9a99`.
- From the [GEO directory](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4150nnn/GSM4150378/suppl/), use files beginning `GSM4150378_sciPlex3_A549_MCF7_K562_`. Remove this prefix from `hashTable_metadata.txt.gz`, `screen_cell.annotations.txt.gz` and `screen_gene.annotations.txt.gz`. Save `screen_UMI.count.matrix.gz` as `rawcounts.gz`, SHA-256 `7d632716aa6ed0fc1780996003d0abc440ff78340609bceaaa4c8ade9345d00a`.

```sh
set -eo pipefail
g++ -O3 validate.cpp -o "$CACHE/validate"
gzip -dc "$CACHE/rawcounts.gz" | "$CACHE/validate" | sha256sum
python -B register_study.py "$CACHE" "$LINCS"
python -B aggregate.py "$CACHE" "$LINCS"
# Only in COPD, with the original reach-expression.npz in BRIDGE
# python -B study.py --extract "$REACH" "$BRIDGE" --check
python -B study.py --check
```

The first hash must equal `7566033538f64e0b1574169b59988b1954b39955527422bab1d875389b69cf66`. The [parser](validate.cpp) writes zero-based gene, zero-based cell and count as little-endian uint32 triples. [Aggregation](aggregate.py) checks the same hash for all 1,007,419,688 entries in the processed file. The [reported gene-label issue](https://github.com/sanderlab/scPerturb/issues/7) matters here. The first label is the header and all 110,983 subsequent labels match the original annotation order. We used the original gene indices. All 978 landmarks match uniquely by human Ensembl ID. Use only finite gene weights for each disease.

We checked every cell barcode against the original cell list and every included well against the plate assignment, cell line, experimental repeat, time and concentration in the original metadata. We retained 24-hour treatments with a single matching ChEMBL ID and matching full parent InChIKey after stripping salts and neutralizing charge. Original structures that lack required stereochemistry are excluded. See [material identities](materials.csv), [plates](plates.csv), [gene map](genes.csv), [plan](plan.csv) and [raw grouped counts](counts.csv.gz). The controls are vehicle wells pooled on the same plate. The same controls can contribute to several comparisons.

[Scoring](study.py) uses log2(1 + counts per million human counts) after summing across cells, subtracts the plate control and takes the negative correlation with the disease direction. A positive sign means a change in the intended direction, however small. The two repeats must each have at least 20 cells per condition and control. Sign checks use the same gene permutation for all related observations. [Results](study.json) include ranks across compounds and levels, median within-profile gene rank correlations and comparison with matched original A549 data where relevant. Cell counts are technical coverage. This adds no patients, independent donors or evidence for clinical benefit.
