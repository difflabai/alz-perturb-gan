# A second neuron assay fails to confirm the tau shortlist

**No compound qualified for a functional retest on the strength of these two screens.** The ensemble of three trained tau and ATP networks selected no miR-132 signals among their first ten new compounds. None of the five measured tau hits with adequate ATP also cleared the RNA threshold. The most conspicuous apparent agreement came from two previously known examples, digoxin and ouabain. Both had low ATP and low surviving-cell counts in the other assays.

## What the model actually selected

We [specified the comparison](PROTOCOL.md) and [pushed the rankings](https://github.com/difflabai/alz-perturb-gan/commit/c77fdb43d0a72c62ba18b75bfab3931ad4c87c3c) before scoring the new measurements. We used a [public neuron screen](https://www.nature.com/articles/s41467-023-43293-0) at 10 µM for 24 hours. Its miR-132-3p signal had to reach 1.5 times the batch vehicle median and exceed every retained vehicle value. There was one well per compound. This tests transfer to a different biomarker. Neither endpoint measures preservation of memory.

| Method | Signals in 10 new structures | Signals in 10 exact tau-screen matches |
| --- | ---: | ---: |
| Trained network | 0 | 0 |
| Closest confirmed tau hit | 0 | — |
| Chemical neighbors | 0 | 1 |
| Ridge | 0 | 0 |
| Measured tau plus ATP margin | — | 0 |
| Random expectation | 0.23 | 0.37 |

The first comparison used the [stored ensemble](../../../paper_watch/drug_screen/results/network.npz) on 776 parent connectivities absent from its training data. The second used archived family-held-out predictions on 433 exact matches. Nine isomer-only matches were kept separate. The 1,218 eligible structures exclude three known examples. All are provisional name-to-structure links. The [registry](registry.csv) records PubChem terms, identities, controls and all exclusions. The [measurements](responses.csv) include the authors' alternative names where different. Identical library codes define the links between GEO and the supplement.

Only 18 of 776 new compounds hit the threshold. A miss in ten slots was quite plausible by chance. Over the entire new panel, the network score's rank association with the fold change was −0.080 (approximate 95% interval −0.155 to −0.009 by resampling 660 chemical groups with marginal ranks fixed). The corresponding association with the authors' adjusted response was −0.069. Neither supports using the tau model to select miR-132 hits. The three paired comparisons had no discordant successes. Triclabendazole was the sole success among the ten archived neighbor picks on the overlap set. It failed the prior tau criterion, and its RNA result came from only 42 target reads. Its batch-matched random-selection probability for at least one success was 0.44.

[All choices and outcomes](scored_picks.csv) · [Random comparisons and alternate controls](performance.csv) · [Paired tests](comparisons.csv) · [Whole-panel associations](rank_checks.csv)

## Which apparent signals survive a second measurement?

| Compound | miR-132 vs vehicle | Worst ATP Z in tau experiment | Surviving cells relative to vehicle in amyloid experiment | Implication |
| --- | ---: | ---: | ---: | --- |
| Digoxin | 3.12× | −3.43 | 0.60 | The lower tau and amyloid readouts accompanied poor viability. |
| Ouabain | 4.56× | −3.45 | 0.47 | Same failure in two independent checks. |
| Nifuroxazide | 1.56× | −0.77 | 1.09 | A vehicle well reached 1.78×. The compound missed the RNA rule and the amyloid rule. |
| Atorvastatin calcium | 0.96× | +0.23 | 0.92 | A separate [neurite assay](../../../paper_watch/drug_screen/neuronal_tolerance/README.md) also raises a functional concern. |
| Saracatinib | Zero target reads | Unknown | Unknown | Only 3,267 miRNA reads in total. The result cannot resolve a lower exposure. |

The [tau study](../../../paper_watch/drug_screen/README.md) tested 5 µM in a different culture. The [amyloid study](../../../paper_watch/drug_screen/amyloid_model/README.md) had yet another design. We compared exact parents and conservatively excluded amyloid rows flagged for identity revision. Of 361 eligible matches to amyloid measurements, four met both the amyloid and survival criteria. None also passed the RNA rule. Drug-induced changes in cell count, ATP, release and miR-132 remain distinct observations. These comparisons cannot establish the cause of a signal.

**Saracatinib stays a low-exposure question.** A 10 µM well is 1,000 times the 10 nM exposure in the [electrical experiment](https://doi.org/10.1002/alz.14044) and about 2,300 times the reported week-52 mean CSF concentration in the [trial](https://pubmed.ncbi.nlm.nih.gov/31329216/). The ratio compares nominal concentrations in different compartments. Neither a positive nor a negative miR-132 reading here would resolve the electrical effect at 2–5 nM.

[Linked readouts](joint.csv) · [Neurite and cell-count coverage](injury.csv)

## Sensitivity to controls and sequencing depth

The paper's processed table retained 42 of the 46 GEO vehicle wells. Forskolin passed in 15 of 25 positive-control wells, with a range from 1/5 to 4/4 between batches. Among eligible compounds 34 of 1,218 passed the primary rule. Restoring the four omitted vehicles changed that to **98**, with all 64 additional calls in a single batch, RSB217. The trained network still recovered zero in ten. The post hoc depth check retained 11 signals among 919 wells with at least 10,000 reads. The shallowest batch, RSB163, supplied 22 of the original 34 calls. Only 17 of 34 were also in the top 5% of the published batch-adjusted measurements. This instability further limits the standalone value of an RNA hit. [Batch checks](batches.csv)

The tables report an unbounded negative log fold where a selected well had zero target reads, and a separate descriptive estimate adding half a target read. The primary classification uses raw counts and no pseudocount. Group-resampled intervals describe chemical variation within this screen. They cannot estimate between-donor replication. The published controls and several exemplars were known in advance. This is a retrospective test.

## Reproduction

Use the [treatment environment](../requirements.txt). Save the [GEO series matrix](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE216nnn/GSE216991/matrix/GSE216991_series_matrix.txt.gz), [raw counts](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE216nnn/GSE216991/suppl/GSE216991_read_count.xlsx) and [supplementary workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC10663445.1/41467_2023_43293_MOESM4_ESM.xlsx) locally. The scripts pin the file hashes. The frozen registry is sufficient to reproduce the comparison. A fresh PubChem lookup is optional and can change over time.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python rank.py
python readout.py /path/to/GSE216991_read_count.xlsx /path/to/supplement.xlsx
python evaluate.py
python -m unittest test_results
# Optional refresh check
python registry.py /path/to/GSE216991_series_matrix.txt.gz /path/to/pubchem-cache
```

The scripts verify the committed tables by default. Use `--write` only to regenerate. The screen and published normalized measurements are from [Small molecule regulators of microRNAs identified by high-throughput screen coupled with high-throughput sequencing](https://doi.org/10.1038/s41467-023-43293-0). The new compound matches, classifications and cross-assay comparisons are our analysis.
