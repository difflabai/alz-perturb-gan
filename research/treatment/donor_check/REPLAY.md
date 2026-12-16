# Replay the donor comparisons

Use Python 3.11 and the [pinned environment](../repurpose/requirements.txt), including NumPy 1.26.4, pandas 1.5.3, h5py 3.15.1 and RDKit 2025.09.6. Run in this directory. The [ParticleGAN 0.18.1 and CellGemma rankings](../repurpose/REPLAY.md) are earlier inputs. This analysis scores measurements. It does not retrain models or use synthetic replicates.

## From the repository

```sh
unset MKL_CBWR
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
sha256sum -c --quiet PREDICTIONS.sha256
sha256sum -c --quiet SHA256SUMS
python -B review.py
python -B position.py
python -B layout.py
python -B rank.py
python -B -m unittest test_donors
python -B ../../build.py --check
```

We recorded the plan at `612310382520c6c11f45bb4fd9ebdf77dbfa2117` and the [predictions](planned.csv) and metadata at `f29e658ee0efcb5f1193a8d9fdb65ab4b53f62e4`. The cutoffs, gene patterns, drug links and eligibility rules stayed fixed. The positional checks were exploratory. The separate neuron plan followed the first comparison at `d7a86f259a7a7f6c35c7bb964c05a2f4dd0e3719`.

## From public measurements

Set CACHE to a writable absolute path outside the repository with at least 18 GB free. The 14.2 GB OP3 input takes most of that space. We used observation metadata first. We read the file index, metadata and raw counts area by byte ranges. Using the full file is simpler. The values, indices, row boundaries and gene identifiers are hashed in [raw.csv](raw.csv). We did not use the processed expression layer.

```sh
set -eu
export CACHE
mkdir -p "$CACHE"
geo=https://ftp.ncbi.nlm.nih.gov/geo
lincs=https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020
(
  cd "$CACHE"
  curl -fLO "$geo/series/GSE119nnn/GSE119291/matrix/GSE119291-GPL25480_series_matrix.txt.gz"
  curl -fL 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL25480&targ=self&form=text&view=full' -o GPL25480.meta
  curl -fLO "$geo/platforms/GPLnnn/GPL96/annot/GPL96.annot.gz"
  curl -fLO "$lincs/geneinfo_beta.txt"
  curl -fLO "$geo/series/GSE279nnn/GSE279945/suppl/GSE279945_sc_counts_processed.h5ad"
  curl -fLO "$geo/series/GSE115nnn/GSE115205/matrix/GSE115205_series_matrix.txt.gz"
  curl -fLO "$geo/series/GSE115nnn/GSE115205/suppl/GSE115205_normalizedFPKM_SAHA_iPSC_Neurons.txt.gz"
  curl -fLO "$geo/series/GSE115nnn/GSE115205/suppl/GSE115205_metaData_SampleSheet_SAHA_iPSC_Neurons.txt.gz"
)
python -B design.py
python -B measure.py GSE119291 --prepare
python -B measure.py OP3 --prepare
python -B position.py --prepare
python -B layout.py --prepare
python -B neurons.py
```

Repeat the repository checks afterwards. The scripts check committed outputs unless passed `--write`. The two landmark archives can be shared across projects. Prepare them once in order. See [GSE119291](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE119291) and the [paper](https://www.nature.com/articles/s41467-018-06515-4), and [OP3](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE279945) with the [dataset report](https://proceedings.neurips.cc/paper_files/paper/2024/file/24c4d51f3ef48dd2dbab78243ecb26a1-Paper-Datasets_and_Benchmarks_Track.pdf#page=18). Refer to each archive for terms of use.

An initial name filter included a zero-labeled phenelzine well in COPD. The unpaired-well check stopped the analysis. The code now joins on the predeclared drug and positive concentration. This left bone and Alzheimer’s scores unchanged. Vehicle wells are compared with other vehicles. Their variance and dependence differ from treated samples. Each OP3 library contains one row of wells with a single vehicle. The plate sensitivity leaves a vehicle out of its own comparison. The GSE119291 position checks use the nearest two vehicles, same-row vehicles when present or other compounds from that batch. In OP3 we compare with other test compounds on the same plate, excluding positive controls and the well itself.
