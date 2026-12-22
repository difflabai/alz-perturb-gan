# Could the models tell which drugs helped people stay independent?

**We would still need a direct check on daily life.** On 20 drugs our model missed the difference in everyday skills by 1.65 points out of 100 on average. Simply expecting the two groups to do equally well missed by 1.67. The model even predicted a small advantage for valacyclovir when the reported score went the other way.

[What changed when we used drug targets?](TARGET_FORECAST.md) We first predicted faster decline on donanemab. The larger study found slower decline.

**This test gives us no reason to change the shortlist.** It used drugs other than [galantamine](MATCHED_EVIDENCE.md). We checked whether a model trained on some families of drugs could recognize help or harm in others. It had a thinking score and Google CellGemma’s estimate of how cells respond to each drug.

## Where would we have been misled?

In [VALAD](https://clinicaltrials.gov/study/NCT03282916?tab=results), a trial of valacyclovir in people with early symptoms of Alzheimer’s disease, thinking scores were worse on treatment. We asked what daily skills would look like at week 78. Here we converted each measure to a 100-point scale. Negative means worse on the drug.

| Daily skills compared with placebo | Points |
|---|---:|
| ParticleGAN and thinking scores alone | −0.11 |
| Add CellGemma with measured tissue | +0.54 |
| Add CellGemma with generated tissue | +0.73 |
| Difference between the reported group averages | −2.44 |

The [trial publication](https://pubmed.ncbi.nlm.nih.gov/41405855/) used changes from the start and accounted for other factors. It found worse thinking on valacyclovir. For daily skills the estimate also favored placebo, but the uncertainty included no difference. This is a warning about the prediction. We cannot conclude that valacyclovir caused a loss of daily skills from those group averages.

## Did the drug score add anything?

The combined estimate got the direction right in **17 of 26 comparisons**, up from 12 using ParticleGAN with thinking scores alone. Giving each training drug another drug’s score got 18 right. We can’t give credit to the cell prediction for that improvement.

We would check what people can do without help, whether the effect lasts and how many stop because of side effects. A better thinking score alone would leave all three questions open.

[Results and replay](MOLECULE_FORECAST_METHODS.md) · [Every estimate](molecule_forecast/errors.csv) · [Other trials](LINKED.md) · [Missing drugs](molecule_forecast/unmatched.csv)
