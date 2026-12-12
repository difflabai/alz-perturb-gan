# Image measurements did not improve the choice of five neuroprotection tests

**Retain direct measurements of all three cell types.** The minimum observed margin was the best ranking on average, although only one of five choices confirmed. That rule requires measuring the entire library. Chemistry alone and three image neighbors both found saxagliptin. Their agreement is on the same compound, study and subsequent repeats. This does not provide two independent replications.

[Original neuron and glia analysis](../glia/README.md) · [Human p38 follow-up](../glia/p38/README.md) · [Study by Birkle et al.](https://doi.org/10.1016/j.isci.2024.109454)

## Same 133 compounds, same later repeats

This retrospective comparison uses the 1 µM challenge in rat cerebellar cultures. Prediction uses six first-repeat quantities outside the held chemical family. For confirmation, at least two of three later repeats must meet the joint neuron rescue, resting neuron and four supporting-cell criteria. Five compounds confirmed. There were 85 matches on the full recorded key and 48 on unique connectivity alone. The 133 compounds span 122 families. Repeated wells and model choices do not increase the number of preparations.

| Rule | Joint confirmations in five | Average precision |
| --- | --- | ---: |
| Three chemical neighbors | 0 | 0.063 |
| Three image neighbors | Saxagliptin | 0.105 |
| Chemical kernel | Saxagliptin | 0.131 |
| Image kernel | 0 | 0.104 |
| Equal mixture | 0 | 0.108 |
| Image response length | 0 | 0.029 |
| Training mean | 0 | 0.029 |
| First measured neuron rescue | 0 | 0.106 |
| First measured minimum across six margins | Losmapimod | 0.353 |

The mixture missed all five slots. Even its best prediction was below the required minimum. Against the chemical kernel the average precision difference was −0.023, with a paired 95% interval of −0.271 to +0.157. Against three chemical neighbors the difference was +0.046, interval −0.073 to +0.228. Of 10,000 family draws 67 contained no positives. Neither the required two families of hits nor consistent superiority to both chemistry rules was achieved.

## What was missed

| Confirmed drug | Mixture rank | First measured minimum rank | First measured neuron-only rank |
| --- | ---: | ---: | ---: |
| Alfuzosin | 7 | 28 | 36 |
| Neflamapimod | 15 | 15 | 26 |
| Saxagliptin | 19 | 18 | 29 |
| Losmapimod | 57 | 1 | 18 |
| AZD1981 | 133 | 12 | 24 |

Saxagliptin ranked fourth by three image neighbors and fifth by chemistry ridge. The two lists shared two compounds. It passed two of three later repeats and only one remained a pass through the paired-plate omission check. The nominal 1 µM culture concentration is about 13 times the [mean total plasma peak](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=d45fc842-2563-4421-86af-a55b3191e19b) for the [parent in the label example](../glia/exposure.csv). The comparison gives no unbound human brain concentration. The [FDA label](https://www.accessdata.fda.gov/drugsatfda_docs/label/2026/200678s030lbl.pdf#page=8) also reports more hospitalizations for heart failure in SAVOR, 3.5% versus 2.8%. These findings do not support repurposing it for Alzheimer’s.

## Sensitivity and controls

* The mixture scored 0/5 after removing the two p38 drugs and 0/5 with the seven-center images. Restriction to exact recorded keys gave one hit, alfuzosin, also subject to an [exposure gap](../glia/README.md). The [127 eligible for the earlier tau model](COVERAGE.md) gave average precision 0.138 for tau with ATP, 0.078 for the mixture and 0.376 for the measured minimum. The first two missed every slot.
* Of 133 image profiles, 126 had positive mean within-compound cosine. Only 10 exceeded 0.565, the 95th percentile for different compound averages. This is a descriptive check of image specificity. These U2OS images measure a different cell type and assay.
* At a quarter, half and all training families the mixture averaged 0.50, 0.30 and zero hits in five. Average precision was 0.104, 0.099 and 0.108. Additional training parents did not reliably improve decisions.

[Protocol](PROTOCOL.md) · [Predictions at freeze](https://github.com/difflabai/alz-perturb-gan/commit/adc87fb) · [Rankings](forecasts.csv) · [Later observations](observed.csv) · [Selections](slots.csv) · [All comparisons](performance.csv) · [Errors](errors.csv) · [Curves](curves.csv) · [Overlap](overlap.csv) · [Shared fitting and tests](https://github.com/difflabai/copd-perturb-gan/blob/34221d4/research/treatment/morphology/FIT.md)

From the COPD treatment checkout under `research/treatment/morphology`, set NEURON to this repository root. Run `python -B choices.py alz "$NEURON"` and `python -B assess.py alz "$NEURON"`. The scripts check the outputs without writing. The intervals condition on fitted ranks and omit training uncertainty.
