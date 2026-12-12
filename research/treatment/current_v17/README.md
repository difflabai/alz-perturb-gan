# Neuronal responses identify a molecule more often than its useful dose

**CellGemma distinguished saracatinib from other molecules in 27/27 comparisons, but matched the right concentration in just 9/27.** All three concentrations have the same number of repeats. Picking one concentration for every saracatinib run also gives 9/27. No RNA ranking separated all functional controls from the injury examples. Keep the [electrical question](../README.md) at 2 and 5 nM open.

## What the models learned

We selected 32,860 cortical L2/3 excitatory neuron nuclei from 540 people in the [PsychAD dataset](https://cellxgene.cziscience.com/collections/84ce6837-548d-4a1f-919f-0bc0d9a3952f). Each held fold has 98 cases and 82 controls. Cells contribute to the donor's aggregate. Nested samples, prompts and random seeds never add donors. See the [study plan](PROTOCOL.md), [selection hash](receipt.json) and [splits](splits.csv).

At 3,000 updates the six new ParticleGAN models predicted only 2.4% to 4.1% of the training case-control difference in standardized principal components. Seed agreement within fold ranged from −0.32 to +0.21. The empirical training direction had cosine 0.93 to 0.97 with the held-out difference. Strong agreement on diagnosis can reflect confounding as well as biology. These are observational tissue samples.

| Approach | Updates | Held-out energy, lower is better | Mean gap error | Cosine with held-out gap |
| --- | ---: | ---: | ---: | ---: |
| Pool diagnoses | — | 1.897 | 1.030 | Undefined |
| Direct training means and empirical distributions | — | 1.869 | 0.345 | 0.944 |
| Unified v17 | 750 | 1.930 | 1.017 | 0.423 |
| Unified v17 | 1,500 | 1.927 | 1.017 | 0.457 |
| Unified v17 | 3,000 | 1.924 | 1.021 | 0.289 |

[Learning curves](learning.csv) · [Held donor errors](diagnostics.csv) · [Separation before scaling](separation.csv) · [Seed comparisons](agreement.csv) · [Six trained generators](fit/)

## Can the ranking separate the controls?

We held out each prompt’s donors from its reference and compared 15 nominal drug exposures at a 320-token limit. Among 135 active outputs, 133 matched the same molecule across seeds and 107 the same molecule and dose. All 153 sequences including blanks reached the cap. The median active prediction contained 153 distinct recognized genes. These results use partial sequences.

| Direction | Favorable vs adverse pairs ordered correctly | Highest-ranked adverse example |
| --- | ---: | --- |
| Raw donor mean | 6/12 | Ouabain at 5 µM |
| Mean in training PCs | 8/12 | Atorvastatin at 20.2 nM |
| Unified v17 | 6/12 | Atorvastatin at 20.2 nM |

The three controls have different functional endpoints and the four adverse examples have different exposures, mechanisms and uncertainties. The [comparison](guardrails.csv) tests a proposed decision rule. This small panel cannot estimate a clinical effect or toxicity rate. No exposure beat both blanks across all folds, seeds and references.

Nifuroxazide at 5 µM ranked first by v17 and second on both direct references. The same molecule previously passed the [tau confirmation](../../../paper_watch/treatment_harms/REPEAT_HITS.md) but missed the [amyloid and miR-132 rules](../mir132/README.md). A [mouse exposure study](https://pubmed.ncbi.nlm.nih.gov/36297506/) failed to support exposure in an intact brain. It has no demonstrated human neuronal benefit at an attainable free concentration here. Do not promote it on these projections.

[All 15 decisions](decision.csv) · [Per-seed scores](drug_scores.csv) · [Blank adjustments](drug_pairs.csv) · [Identity test](retrieval.csv) · [Saved sequences](draws/)

## Replay

Run in this directory. Obtain the public data with `python -B census_slice.py /path/to/data` in the [separate Census environment](census-requirements.txt). Input and source hashes are checked on the selected data, so HDF5 container layout does not need to be identical. Keep the individual data locally. For the following use [the treatment environment](../requirements.txt), including ParticleGAN 0.18.0 and the [explicit ALZ v17 recipe](../formulation.json). The release identifier in that recipe is historical. The current runner checks 0.18.0 on entry. The CellGemma comparison uses the pinned model and decoder in [generate.py](../generate.py).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B test_condition.py
python -B inputs.py /path/to/data
python -B v17.py /path/to/data
python -B diagnose.py /path/to/data
python -B separation.py /path/to/data
python -B drugs.py
```

To fit from scratch, use `--force` on the training command in a separate checkout. The existing generators are loaded and replayed by default. For new GPU predictions run `python -B ../generate.py --device cuda:0 "$PWD"` with an empty draws directory. A longer generation check uses `python -B extend.py --device cuda:0` followed by `python -B drugs.py --long --write`. The original 320-token runs are retained for comparison.
