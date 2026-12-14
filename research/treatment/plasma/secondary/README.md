# Can we trust a single secondary activity?

**Ask the assay authors to check CNR1 before using those labels to prioritize a drug.** The [source study](https://www.nature.com/articles/s41467-023-40064-9) highlights losartan and glipizide. Both were among seven strong displacement results that failed to meet the same cutoff in a second binding assay. The protocols differ. The discrepancy is a question about assay interpretation, with no demonstrated implication for an individual patient's treatment. [Private draft](share.md)

![Two human CNR1 binding assays and the agonist and antagonist results](cnr1.png)

## Does this change the case for losartan?

Keep [the earlier bone decision](https://github.com/difflabai/osteoporosis-perturb-gan/tree/research/treatment-focus/research/treatment/bone_exposure). The new mechanism depends on which record one chooses. A reported 1.2 nM displacement AC50 falls below the clinical compilation’s estimated free peak of 10.3 nM. In the other binding assay the corresponding value is **above 10,000 nM**. Both calcium readouts are above 30,000 nM. The ratio of the second binding result to the first exceeds 8,300. We cannot infer CNR1 engagement in bone from these data.

* We [fixed a follow-up](DISCORDANCE.md) after seeing the four losartan records. Among the same 120 full InChIKeys, seven met 1 µM in assay 15916 alone, one in 3235 alone (imipramine), none in both, and 112 in neither. Restricting to exact DrugCentral matches retained the seven disagreements in 104 pairs. Among the five displacement hits with cellular measurements, none met 1 µM in either the agonist or antagonist readout. [Matched hits](displacement.csv) · [All counts](cannabinoid.csv)
* Losartan’s 15916 summary uses one of two curves. The source prioritizes exact values over censored ones. We do not know the value or shape of the other curve. In this table the DrugCentral, ChEMBL and subscription activity columns supply no corroborating values for either highlighted drug in these four assays. [Source fields](source_controls.csv)
* Including nonpreferred records adds candesartan cilexetil to the list, yielding zero of eight in 122 matched records. Candesartan itself has a lower bound above 10 µM in both binding formats. [Additional records](additional_matches.csv) · [All-record sensitivity](including_nonpreferred.csv)
* There is no universal expectation that two assays on a receptor give the same result. Of the other eight pairs of human binding formats in [the source](binding_pairs.csv), the exact-match comparisons include three of three confirmed at ADRA1A and zero of two at DRD1. The CNR1 observation was selected for follow-up. No experiment here identifies its cause.

## How well did ML find unexpected activities?

For the [locked prediction comparison](PROTOCOL.md) we reserved 299 unique parent structures across three disease projects and the [neuron and glia panel](../../glia/README.md). Only 76 matched unique standardized structures and 71 had eligible measurements. We kept separate assays separate, excluded annotated mechanisms, and treated ambiguous censoring as unknown. A missing mechanism flag can include intended pharmacology. We cannot use these data to estimate drug safety.

A kernel model learned on 1,526 other parents. We [locked all predictions](https://github.com/difflabai/alz-perturb-gan/commit/6f3e91a) before testing them. Among 64 drugs with at least 20 measured eligible assays, 51 of 2,502 measurements met 1 µM. Ranking only measured assays gave the following results. Average precision by drug uses the 19 drugs with both classes.

| Five choices per drug | Hits in 320 choices | Mean average precision by drug | Pooled average precision |
| --- | ---: | ---: | ---: |
| Training prevalence | 13 | 0.241 | 0.044 |
| Five nearest structures | 28 | 0.419 | 0.248 |
| Kernel ridge | 30 | 0.525 | 0.421 |

Kernel ridge improved average precision on 14 drugs and tied on five relative to neighbors. Its top-five yield improved on three drugs and worsened on two. The mean gain of 0.031 hits per compound had a paired resampling interval of −0.047 to +0.125, so **it missed the advance rule**. Removing exact scaffold matches still gave 28 versus 24 hits in 310 choices on the shared panel. In the 23 assays common to all training sizes, the kernel selected 10, 10 and 9 hits with a quarter, half and all the training drugs. On the full candidate panel including unmeasured assays, it selected 24 confirmed hits with 198 unknowns among 380 choices. The neighbors selected 21 with 196 unknowns. The losartan CNR1 activity came [38th of 62](cannabinoid_rank.csv) by kernel score.

[Structure matches](alignment.csv) · [Training exclusions](train_audit.csv) · [Forecasts](forecast.csv) · [Test exclusions](test_audit.csv) · [Choices](picks.csv) · [Individual drugs](individual.csv) · [Comparisons](comparison.csv) · [Learning curves](metrics.csv)

## What the concentrations change

* Across 56 compounds with interpretable free parent peaks, 52 of 4,242 measurements were within the source authors' review threshold of ten times the peak, with 531 unresolved bounds. Changing that peak by a factor of three yielded 31–77 flags. We retained all assays for this review regardless of their training coverage. [Margins and sources](drug_margins.csv) · [Flagged or uncertain results](concentration_flags.csv)
* **Alzheimer’s.** In the 83 eligible memantine measurements, estrogen receptor binding at 1.6 µM was below the 5 µM laboratory comparison and above the 10 nM forecast. The [glia experiment](../../glia/README.md) used exposures above some oral peaks. An unannotated result at a nominal concentration cannot explain a protective response by itself.
* **COPD.** Quercetin at 1 µM had no flags among 86 measured assay groups. This panel misses genistein and resveratrol entirely. Daptomycin had an isolated 30 nM PDE4A result. A cell-free activity does not establish a local lung exposure or respiratory benefit.
* **Bone.** The dasatinib EGFR result was 27 nM, around 4.4 times the compiled free peak. Keep it separate from the combination trial and from the unconfirmed losartan observation. The same laboratory concentration can test several targets. [Nominal comparisons](nominal.csv) · [Activities at or below them](nominal_flags.csv)

## Replay

Use [the source workbook and environment](../DATA.md) with scikit-learn 1.4.2 and Matplotlib 3.10.9. The first command writes two compressed working tables beside the downloaded workbook. The others verify input hashes and derived tables. Reported concentrations use µM in the tables and nM in the figure. We used the preferred record flag in S Data 1. S Data 2 supplied the structures and clinical exposures. S Data 3 identified the assay types. We standardized structures, recalculated margins, fit models and constructed the chart. [Sutherland et al., 2023](https://doi.org/10.1038/s41467-023-40064-9) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B secondary.py "$DATA"
python -B match.py "$DATA"
python -B predict_extra.py "$DATA"
python -B reveal.py "$DATA"
python -B consistency.py "$DATA"
python -B -m unittest test_secondary
python -B binding_figure.py
```
