# Could we recover the tau signals the model couldn’t name?

**We ranked all 1,516 drugs and missed every tau signal in our first five.** Our first signal ranked 195th. Using the first lab reading for both tau and cell energy found four in five. Using tau alone gave us five drugs with low cell energy.

![Strychnine was the first lab signal at 195 of 1,516. Suloctidil fell from eighth with the forward model to 320th when we combined scores.](../../../docs/expanded.svg)

## The check worth keeping

Use the **first measured change in both tau and energy** to decide what deserves another lab check when that measurement is available. The first measurement contributes to the outcome and costs a test for every drug. It has an advantage over a prediction. Of these five picks, four had later results and three passed the later test. Looking at tau alone gave zero early passes and five energy flags. We can mistake harm to a cell for a promising result. [Earlier lab comparisons](../wider_tests/FIRST.md)

* **Suloctidil** fell from eighth to 320th when we added the RNA match. It came fourth by chemistry. Its lowest energy reading passed by only 0.035 standard deviations. A [stroke trial](https://pubmed.ncbi.nlm.nih.gov/2988158/) recorded suspected liver injury. It remains a test of ranking quality.
* **Fluvastatin** passed both the original and later tau checks. The simple three-neighbor method put it fourth. We put it 367th. It had no measured RNA in this panel. A [separate amyloid comparison](../../../paper_watch/drug_screen/amyloid/README.md) missed the required change in Aβ42. The original tau signal was at 5 µM. We do not have a comparable free brain exposure or evidence of better memory here.
* **Atorvastatin** and **berberine** passed both the original and later tests. The [atorvastatin trial](https://pubmed.ncbi.nlm.nih.gov/20200346/) found no clear clinical benefit for mild to moderate Alzheimer’s. A [separate human neuron screen](../wider_tests/README.md) flagged damage with berberine. Before pursuing a new use we need preserved neuron function at a tolerable exposure, then meaningful preservation of memory and independence.

Our five were fipexide, sertaconazole, quinacrine, CPD000058411 and tetracaine. None had later measurements in this comparison. Sertaconazole raised an early energy flag. Chemical forms are in the [drug table](../wider_tests/outcomes.csv).

In the [five-day neuron screen](../../../paper_watch/drug_screen/PROTOCOL.md), the ratio of phosphorylated to total tau had to fall below −2 standard deviations with cell energy at least −1 on each of two readings at 5 µM. A lower energy reading is a flag. Six of 13 early signals were beyond the original network’s output list. **None of those six had a matching drug RNA measurement.** All six therefore depended on our weakest step.

## A fair comparison on the same drugs

We counted **13 signals, 1,503 misses and 0 unresolved** in 1,516 compounds. Here a signal means lower tau with preserved energy. A separate check flagged 172 compounds. The final column repeats the five-pick test on only the 1,086 drugs with nearby RNA measurements. All rows use the same outcome and number of picks within each column. A dash means a ranking required the smaller group.

| Ranking | Signals in 5 | Unclear in 5 | Flags in 5 | Signals in 10 | Signals in 5 with RNA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both scores | 0 | 0 | 1 | 0 | 0 |
| Forward model | 0 | 0 | 4 | 1 | 1 |
| Internal RNA match | 0 | 0 | 1 | 0 | 0 |
| Chemical structure | 1 | 0 | 3 | 1 | 1 |
| Three chemical neighbors | 1 | 0 | 0 | 1 | 0 |
| Both with measured tissue | 0 | 0 | 3 | 0 | 0 |
| Both with compressed tissue | 0 | 0 | 2 | 0 | 0 |
| Forward with direct RNA similarity | 0 | 0 | 1 | 0 | 0 |
| Forward with genes shuffled | 0 | 0 | 0 | 0 | 0 |
| Forward with the direction reversed | 0 | 0 | 1 | 0 | 0 |
| Forward with estimates for everyone | 0 | 0 | 0 | 0 | 0 |
| Earlier tissue combination | — | — | — | — | 0 |
| First tau and energy reading | 4 | 0 | 0 | 5 | 3 |
| First tau alone | 0 | 0 | 5 | 2 | 1 |

All five picks had measured RNA. Three were outside the original network’s output list. None of the newly covered drugs passed in our first five. With the [stricter identity filter](../wider_tests/identity.csv), the first signal ranked 192 of 1,515 compounds. Training with a quarter, half and all available families put the first signal at ranks **204, 149, 195** respectively.

The combined list and forward list shared 0 of five. The difference was 0 signals, with a paired 95% range of 0.000 to 0.000. We held the selections fixed and reweighted whole chemical families together 10,000 times. A zero-width interval here means neither list found a signal. We cannot use it to rule out future differences. We required two additional signals even under unfavorable assumptions about unresolved cases, at least the same number of signal families, no extra flags and a positive lower limit against every main alternative. We also required a tie or better with our earlier method on measured drugs. **This method did not qualify.**

## What did we connect?

1. **Forward model.** Google’s [CellGemma](CONTEXT.md) and chemical structure tell us which drugs resemble each other. We used the existing lab prediction, with the drug’s whole chemical family left out of the lab fit. This measures how well we can recover outcomes inside this published study.
2. **Internal RNA match.** The [first reverse search](INVERSE.md) could only name drugs the network already had on its list. Here we compare the patterns it calculates inside the network when it sees drug RNA and when it sees the tissue change we want. We used the three DrugReflector models, their second hidden layer and the difference between a change and its opposite. All 978 gene names were matched after resolving two aliases, [DIPK1A](https://www.ncbi.nlm.nih.gov/gene/388650) and [DMAC2L](https://www.ncbi.nlm.nih.gov/gene/27109). The tissue input covered 938 of these genes. The networks may have encountered these public drug profiles during training.
3. **Combine the ranks.** ParticleGAN 0.19.0 supplies the [generated tissue patterns](INVERSE_PLAN.md). We compared the same generated, measured and compressed tissue inputs on both sides. We averaged the two percentile ranks and used the full chemical identifier to break remaining ties. We repeated this with cell measurements and a simple eight-component compression.

### Could we estimate missing RNA scores?

The real question is whether a forecast helps when a drug has no suitable RNA measurement. We used chemical structure and CellGemma to predict **one similarity score** from drugs in other families. We used actual scores whenever possible. 430 of 1516 drugs needed an estimate. The lab outcomes were already measured independently of this calculation. We assigned no invented outcome and did not count extra donors.

We tested this step by hiding existing scores from the same family. Lower absolute error is better. A rank correlation near zero means the estimated order tells us little. The mean varies when a different family is removed. We show only error for the mean.

| Score estimator | Mean absolute error | Rank correlation |
| --- | ---: | ---: |
| Structure and CellGemma | 0.072 | −0.057 |
| Structure alone | 0.072 | −0.050 |
| Training mean | 0.070 | — |

Both estimators had larger absolute error than predicting the training mean. Filling in the six missing signals with these estimates gives us little confidence.

## Check our work

This is retrospective. We knew past outcomes. We recorded the [plan](https://github.com/difflabai/alz-perturb-gan/commit/f144db119f2f20faf87e8bf232df327ff8769877) and saved the [new ranks and picks](https://github.com/difflabai/alz-perturb-gan/commit/cd332ee7afe71239dd85f4ec822c52b85ad9d56a) before joining them to the results. The [first-reading comparators](../wider_tests/FIRST.md) use published observations and are reported separately from model selection.

[Plan](EXPANDED_PLAN.md) · [Coverage](expanded/coverage.csv) · [Prediction quality](expanded/accuracy.csv) · [Each method](expanded/results.csv) · [Paired differences](expanded/paired.csv) · [First ten](expanded/first_ten.csv.gz) · [Every lab signal](expanded/signals.csv.gz) · [Decision](expanded/decision.json)

Use the [research environment](../requirements.txt) on CPU. Set LUNG, BONE and NEURON to the three project roots. Set LINCS to the [frozen public metadata](https://github.com/difflabai/copd-perturb-gan/blob/b9e6574a072ba5916f9ee1dea31da56c6ad2c517/research/treatment/lincs/REPLAY.md) directory. Use the [older neuron study](CONTEXT.md) SOURCE and CACHE.

Set DR to the local directory containing the three [research checkpoints](https://doi.org/10.5281/zenodo.17437512) under the [publisher’s terms](https://github.com/Cellarity/drugreflector/blob/27119b7ac963b142b59894c835223c726afc5fa4/LICENSE.txt). This is a noncommercial comparison with an independent CPU reader. It verifies all three file hashes.

```sh
export PYTHONPATH=..:../trial_effects
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B expanded_infer.py "$DR" "$SOURCE" "$CACHE" --check
python -B expanded_rank.py --check
python -B expanded_eval.py --check
python -B -m unittest test_expanded
```
