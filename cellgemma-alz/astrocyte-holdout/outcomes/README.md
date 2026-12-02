# What the astrocyte assays could detect

Removing **APOE** from cultured human astrocytes lowered one stress readout and raised another. Two measurement methods agreed on both directions. **SLC9A8** was the clearest gene to retest for a shift in RNA toward the control brain pattern. Its rank varied with the people used to define that pattern. Neither result establishes a therapy candidate.

We reanalyzed published experiments. The NeuroKO researchers made the knockouts and measured the cells. Our follow-up used the 123 development targets and kept the 61 reserved knockout responses sealed. [NeuroKO preprint and assay methods](https://www.biorxiv.org/content/10.64898/2026.10.13.758778v1.full)

## A genetic effect that showed up in two methods

**APOE knockout lowered CellROX and raised BiP**, a marker associated with endoplasmic-reticulum stress. Of the four distinct genes that repeated on either shortlist below, APOE was the only one in the authors’ individual-knockout validation panel. The table gives the published log2 changes versus intergenic control and their conversion to relative change. [Source workbooks](https://zenodo.org/records/23260389) · [Validation readout](results/assay_check.json)

| Astrocyte readout after APOE knockout | Individual-knockout flow cytometry | Individual-knockout imaging |
| --- | ---: | ---: |
| CellROX | −0.559 (32% lower) | −0.229 (15% lower) |
| BiP | +0.905 (87% higher) | +0.488 (40% higher) |

The two methods agreed within the same study. The oxidation and BiP assays were separate experiments. APOE guides also became less abundant in one of two pooled survival experiments. APOE gives us a measured example of a knockout for which lower oxidation-sensitive fluorescence coexists with a higher marker of protein-folding stress. Whether the cells function better remains open.

## A measurable intervention outcome

The NeuroKO authors challenged cultured astrocytes with menadione and measured CellROX, a fluorescent readout sensitive to oxidation. We asked whether one raw fluorescence reading could distinguish the strongest challenge from untreated cells in an experiment left out of calibration. For each of three biological replicates, we set the threshold using only the other two. All three untreated samples and all three strongest-exposure samples were classified correctly. The strongest exposure gave **2.22×, 1.97× and 3.32×** the untreated reading in the respective replicates. [Source study, Figure 4 and assay methods](https://www.biorxiv.org/content/10.64898/2026.10.13.758778v1.full) · [Computed calls](results/assay_check.json)

| Menadione exposure (µM) | 0 | 4 | 20 | 100 | 500 | 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Replicates above their independently fitted threshold | 0/3 | 0/3 | 0/3 | 0/3 | 1/3 | 3/3 |

Fluorescence rose at every step in all three experiments. At **100 µM**, the exposure the authors used in the knockout screen, it was **57%, 55% and 46% above each experiment’s untreated control**. The cutoff trained on 1,000 µM missed all three. We then fitted the same rule to the actual screening exposure, again leaving each experiment out in turn. It correctly classified **all three exposed and all three untreated samples**. A cutoff fitted for an extreme exposure can miss a sizeable change at the exposure of interest. The dose-specific comparison was exploratory and reused three experiments. Its performance on new cultures is unknown. [Published screening conditions](https://www.biorxiv.org/content/10.64898/2026.10.13.758778v1.full) · [Per-experiment measurements and thresholds](results/assay_check.json)

## Which measured RNA signals repeated

Only **2 of the 10** highest SEA-AD reversal scores from batch 1 also made the top 10 in batch 2. Unrelated top-ten lists of 123 genes would overlap by 0.81 on average (one-sided overlap p = 0.188). Both shared genes scored positively with each of their two selected guides in each batch. Across the 120 targets with enough cells for two guides, comparing different guides across batches gave rank correlations of 0.12 and 0.11. [Guide-level results](results/guide_checks.csv)

| Knockout | SEA-AD rank in batches 1 / 2 | Independent human astrocyte reference rank in batches 1 / 2 | What the functional screen added |
| --- | ---: | ---: | --- |
| **SLC9A8** | 1 / 5 | 32 / 30 | RNA pointed toward control in both references and batches. CellROX high-bin enrichment was positive in both replicates. |
| **STK11** | 4 / 4 | 3 / 108 | The independent-reference score changed sign across batches. Its guides shifted toward lower CellROX in both replicates and were strongly depleted in one survival replicate. |

SLC9A8 was close to the independent-reference upper-quartile rule and missed it in one batch. Its consistent direction is a reason to retest the RNA finding. The independent reference used 472 Alzheimer and 1,699 control astrocyte nuclei from the Grubman entorhinal cortex study, aggregated into three two-donor libraries per diagnostic group. Both reference comparisons reuse the same NeuroKO perturbation cells. [Independent reference study](https://www.nature.com/articles/s41593-019-0539-4) · [Target scores and ranks](results/target_outcomes.csv)

We tested how sensitive the two RNA leads were to the people defining the independent reference. We left out one Alzheimer donor pool and one control pool at a time, rebuilt the 2,000-gene reference and ranked all 123 knockouts again. **SLC9A8 pointed toward control in both batches in all nine comparisons**, but made the top 30 in both batches only once. Its rank ranged from 27 to 74 in batch 1 and from 5 to 89 in batch 2. **STK11 never pointed toward control in both batches** in the nine comparisons. The nine references share donors and use the same knockout cells. This measures sensitivity to donor selection, and provides no new independent replication. [All nine comparisons](results/reference_sensitivity.csv)

Across all 123 genes, mean SEA-AD reversal and mean CellROX enrichment correlated only −0.113. CellROX rankings themselves correlated −0.066 between the two pooled screen replicates. APOE, MAF and STK11 appeared in both low-CellROX top tens, but none met all the effect-size, guide and survival criteria fixed for this follow-up. The RNA score alone did not pick out a reliable low-oxidation phenotype. [Exploratory design](DESIGN.md) · [Summary](results/summary.json)

## What would count as a useful next outcome

A treatment-relevant result would be a knockout that closes a measurable gap between disease-model and matched healthy astrocytes, while preserving cell number and function. For example, in a donor pair where the healthy oxidation signal is 1.00 and the disease-model signal is 1.55, a treated reading of 1.28 closes about half the gap. Those numbers illustrate the endpoint. The chemical exposure experiment measured assay sensitivity, and has yet to show that an Alzheimer model has this gap.

Measure glutamate uptake alongside viable-cell counts to tell whether the surviving astrocytes still perform a normal function. Measure BiP as well, because the APOE result shows that the two stress markers can move in opposite directions. Repeating that combination in independent donors would support a cellular rescue claim. To credit a model with **predicting** rescue, record its ranking before seeing any responses from those knockouts and compare that ranking with the measured outcomes.

## A direct test for treatment discovery

If we can fund one new experiment, I would ask whether an existing drug can preserve the branches that human neurons use to communicate. Start with compounds for which we have evidence about how much active drug reaches the human brain at tolerated doses. Record the predicted rankings before the lab measures the compounds. Give a simple ranking based on existing evidence the same test as the model.

There is a positive control for this experiment. Halim and colleagues grew human neurons with astrocytes and induced a buildup of fats inside the cells. Astrocytes carrying the common APOE3 variant reduced damage to the branches of APOE4 neurons. Astrocytes carrying APOE4 or lacking APOE did not produce that rescue. A lab can first reproduce this difference to establish how much improvement its assay can see. This model reproduces one form of injury relevant to Alzheimer’s. [Human neuron and astrocyte study](https://pubmed.ncbi.nlm.nih.gov/41867897/)

Compare treated and untreated cultures by scoring damage to the branches without knowing which compound each culture received. Count surviving neurons and astrocytes, test whether the neurons still communicate electrically, and repeat the most promising effects in cells from independent donors. Advance a compound if those effects repeat at a concentration achievable in the brain with an acceptable margin before harm. An improvement confined to a concentration people cannot tolerate is a reason to stop. Trials in people would ultimately have to show a benefit in memory or everyday function over time.

SLC9A8 merits a comparison as a biological hypothesis. Its deletion shifted astrocyte RNA in our data. Reducing the same gene in adult mouse eyes damaged the light-sensing cells, which makes the retina a specific concern for a drug that inhibits this target throughout the body. That experiment does not quantify the risk in humans. It does change the priority I would give a broad inhibitor, relative to testing whether we can protect neurons with compounds whose brain exposure is already known. [Adult mouse retinal study](https://pubmed.ncbi.nlm.nih.gov/29958869/)

## Background from PR 45 and the original repeatability test

The original screen included 192 astrocyte, 209 neuronal and six microglial targets. COG3 knockout in astrocytes scored +0.146 against the SEA-AD astrocyte reference. The score measures directional similarity. Its magnitude cannot be interpreted as percentage recovery. In microglia, the measured AGFG2 response scored +0.145 against HypoAD and −0.032 against SEA-AD. The donor reference alone could change the sign. [Measured scores](https://github.com/difflabai/alz-perturb-gan/blob/6b79cde/cellgemma-alz/run/p2_screen.csv)

The method originally used to declare a hit shuffled genes individually, breaking correlations among genes that move together. It flagged 65 of 192 astrocyte knockouts (33.9%) at a cutoff where a standard normal reference would put 0.27%. The 33.9% is the observed fraction flagged across real knockouts. It cannot tell us how many were false positives. Resampling donors held the knockout measurements fixed, so we withdrew the candidate statistics and retained the measured scores. [Statistical audit](https://github.com/difflabai/alz-perturb-gan/blob/6b79cde/cellgemma-alz/LEDGER.md)

### What the models predicted

Predicting the RNA response by averaging the other measured targets beat zero-shot CellGemma on both datasets. Higher correlations indicate better agreement across genes.

| Cell dataset | Other targets’ average | CellGemma |
| --- | ---: | ---: |
| Astrocytes, 11 targets | 0.607 | 0.358 |
| Microglia, 6 targets | 0.424 | 0.262 |

PR 45 did fit models in separate experiments. Its microglia decoder reached 0.701 when given the true residual gene list for the test target. For FOXF1 and APP, the separate ParticleGAN experiment supplied the network with a summary of the held-out knockout’s own cells at generation time. Neither experiment established prediction for a genuinely unmeasured target. [Benchmark and P2-7 review](https://github.com/difflabai/alz-perturb-gan/pull/45)

### What repeated in the two batches

In the full 195,306-cell NeuroKO astrocyte dataset, 184 targets met the coverage criteria. We reserved 61 entire knockouts. Across the remaining 123, reversal ranks correlated 0.277 between sequencing batches (95% target-bootstrap interval 0.106–0.439, one-sided shuffled-target p = 0.0007). Signed distance along the same pattern gave a correlation of 0.262. We detected some repeatable ordering. The observed correlation fell short of the 0.30 cutoff chosen before reading batch outcomes, so this run trained no network, used zero GPU-hours and left all 61 reserved responses sealed. [Frozen protocol](../PROTOCOL.md) · [Run results](../results/result.json)

## Reproduction

The [design](DESIGN.md) was committed before computing the new shortlist or cross-assay results. The subsequent [assay check](ASSAY_CHECK.md) states what was known before the exposure reanalysis. The intermediate-dose table reuses the thresholds from the strongest-versus-untreated comparison.

Place the [GSE138852 counts and covariates](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE138nnn/GSE138852/suppl/) in a local source directory as `counts.csv.gz` and `covariates.csv.gz`. Add the three workbooks with “PhenoScreen” in their original names from [NeuroKO](https://zenodo.org/records/23260389). The scripts verify the source checksums. Run both commands from this directory.

```sh
OPENBLAS_NUM_THREADS=1 python measure.py /path/to/iAstrocytes.h5ad /path/to/sources /path/to/new-results
python assay_check.py /path/to/sources /path/to/new-results
```
