# AZD1981 reached three different cell readouts. How far does it translate?

**Ask for a human neuron function and exposure check.** In 5xFAD mice, AZD1981 closed about 26% of the immature-neuron count gap and 34% of the mature-neuron gap to wild type. Both favored treatment even allowing for the removal of one mouse within the graph scale. A two-pixel reading change can move the first estimate below our 25% cutoff. Human cells under challenge showed favorable changes in two readouts at 10 µM. Without challenge both shifted the other way. Human central exposure is unresolved and a clinical interaction with warfarin is documented. These findings justify clarification and independent replication. They do not show preserved memory or independence.

[Figure and questions for investigators](share.md) · [Plan](PROTOCOL.md) · [Forecasts recorded before graph measurements](https://github.com/difflabai/alz-perturb-gan/commit/98b6efd) · [Separate randomized COPD evidence](https://github.com/difflabai/copd-perturb-gan/blob/aff4ed8/research/treatment/crth2/README.md)

![In four matched endpoints AZD1981 closed 21 to 34 percent of the count gap compared with forecasts of 51 to 71 percent. Predicted free brain drug lies well below the nominal culture concentrations.](azd1981.png)

## How did this candidate surface?

**The measured repeats prompted the follow-up.** We rechecked the [227-compound study](../README.md) after the later results were known. The trained tau and ATP models placed AZD1981 twelfth among 217 scoreable compounds. The first weakest measured margin ranked it eighteenth. The combined chemical and target model ranked it 24th. None of these top-five lists selected it. At nominal 1 µM, it missed the initial rule but passed all three later tests combining rat neuron preservation with retention of microglia and astrocytes. The median neuron gap prevented was 55%. Only one of three passed when the glial threshold rose from 80% to 90%. [Rankings](screen.csv) · [Challenge and resting measurements](../replicates.csv) · [Sensitivity](../stability.csv)

## Did the size of the signal carry across injuries?

We compared [Jiang et al. 2023, Fig. 7](https://doi.org/10.1126/sciadv.adg8148) with [Yang et al. 2025, Fig. S9](https://doi.org/10.1126/sciadv.adv1492). In each case, divide the treated-minus-untreated difference under injury by the difference between unaffected controls and untreated injury. A value of 100% means reaching the control group's mean during follow-up. There was no pretreatment assessment of loss in each mouse. These are related research teams and two distinct kinds of injury. Do not treat them as independent replications of Alzheimer’s disease.

| Cell readout | Immune injury, four per group | 5xFAD, five per group | Reading range for 5xFAD |
| --- | ---: | ---: | ---: |
| Total proliferating cells | 70.7% | 20.9% | 16.3–25.6% |
| Radial glia-like | 66.1% | 22.9% | 18.1–27.7% |
| Amplifying progenitors | – | 19.3% | 14.8–23.9% |
| BrdU/DCX, immature neurons | 50.7% | 25.6% | 22.0–29.1% |
| BrdU/NeuN, mature neurons | 56.6% | 34.3% | 30.4–38.2% |

In the 2023 animal sheet, all four drug groups under injury separated completely from their injured vehicle controls. With four per group, the smallest possible exact two-sided label permutation P is 2/70. All four comparisons hit that minimum, giving Holm-adjusted P = 0.114. The absolute drug advantage was larger with injury than without in each case. The signs held on removal of any observation. The culture sheet also had **identical entries in D49–D52 and E49–E52**, two different GFAP groups. We kept the values as supplied and excluded that endpoint from forecasts by design. No assumption was made that rows link across groups. [Source estimates](immune.csv)

The 2025 bars suggest a smaller effect throughout. The 2023 endpoint-by-endpoint forecasts missed by **35.1 percentage points** on average. Predicted closure of half the gap missed by 24.1 points, zero by 25.9, and the rat neuron result by 28.6. Only one of six pair orders was correct for the matched forecast. Replacing each estimate with the mean of the other three necessarily reverses that ordering. Four correlated measurements cannot validate a prediction system. [Original forecasts](forecast.csv) · [Errors](errors.csv)

For the bars, two-pixel movements of treated, injured and healthy estimates are independent sensitivity checks on image reading. Several points overlap. In the seven mouse groups where five markers could be distinguished, means from centers agreed with bar heights within a pixel. We left unresolved values missing. At the observed bar means, assuming only that each point is within the displayed scale, dropping the most unfavorable possible single observation leaves both neuron comparisons positive. Their worst remaining gap fractions are just 3.4% and 10.2%. This bound allows a sign change in each proliferation readout. The ranges are neither confidence intervals nor new significance tests. [Measurements](plot.csv) · [Omission bounds](outcomes.csv)

## What about human cells?

In the 2025 S8C comparison of human induced neural progenitor cells (three experiments), the plotted DCX-positive fraction under CHI3L1 was about 5.8% with vehicle versus 10.5% with AZD1981. The corresponding caspase-positive fraction among DCX-positive cells was 20.2% versus 6.3%. These means closed about 85% and 86% of the respective gaps to unchallenged vehicle. Without CHI3L1, DCX moved from 11.4% to 9.2% and the caspase readout from 4.1% to 5.3% with drug. These directions warrant checking. They do not establish toxicity or mature neuronal function. The source labels describe the plotted fractions with slightly different caspase terminology. We did not infer individual survival from fractions with changing denominators.

## Is the active concentration plausible?

The [DP2 pharmacology](https://doi.org/10.1111/bph.12053) gives approximate binding IC50 values of 4 nM in humans, 3 nM in rats and 8 nM in mice. Rat aldose reductase was also inhibited at roughly 40 nM. The human aldose and aldehyde reductase values were about 6.3 and 1.6 µM. The 10 µM human cell challenge exceeds both nominal values. Species, assay format and binding differ. These activities complicate attribution of the neuron findings to DP2 alone. [Potencies](potency.csv)

The [plasma model](../../plasma/README.md) predicted 1.06% free versus 2.86% by equilibrium dialysis and 2.8% in the second report. That is a 2.7-fold underestimate, worse than the training median (1.5-fold error). We used measured binding. Our [brain distribution model](../../brain_exposure/README.md) trained on 111 animal drugs predicted an unbound brain-to-plasma ratio of 0.165. The closest training molecule had similarity 0.254. The forecast is uncertain. No unbound human brain measurement for AZD1981 was in these sources. [Frozen estimates](models.csv) · [Binding check](binding.csv)

| Historical study group | Observed parent plasma peaks | Free plasma using 2.86% | Model scenario for free brain | S-warfarin exposure ratio |
| --- | ---: | ---: | ---: | ---: |
| 100 mg twice daily | 3.65–5.70 µM | 104–163 nM | 17–27 nM | 1.4 (1.22–1.50) |
| 400 mg twice daily | 9.03–13.8 µM | 258–395 nM | 43–65 nM | 2.4 (2.11–2.64) |

The [human interaction study](https://doi.org/10.1111/bcp.13102) reports these plasma peaks for two individuals per group and the S-warfarin AUC ratios with 95% intervals in 13 and 11 participants. These are historical exposures only. We did not scale them to the higher COPD regimen. A simultaneous brain peak cannot be assumed. Applying the earlier model’s 4.25-fold error factor to the largest scenario gives about 277 nM. Even a ratio of one gives 395 nM, below the nominal screen concentrations. The smaller predicted values are above the isolated receptor binding estimate. The decisive missing quantities are free central drug, target engagement and function at that exposure, alongside effects without challenge. [All assumptions](exposure.csv) · [Interaction](interaction.csv)

## Reproduce

Use the [pinned environment](../../requirements.txt) and Poppler commands `pdftotext` and `pdfimages`. Obtain the [two distribution model inputs](../../brain_exposure/README.md#replay) as `$DATA/kp2.PDF` and `$DATA/kphuman.pdf`. Keep third-party data outside the checkout.

```sh
cd research/treatment/glia/azd1981
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$AZ"
base=https://pmc-oa-opendata.s3.amazonaws.com
curl -fsSL "$base/PMC10530095.1/sciadv.adg8148_data_file_s1.zip" -o "$AZ/sciadv.adg8148_data_file_s1.zip"
curl -fsSL "$base/PMC12273788.1/sciadv.adv1492_sm.pdf" -o "$AZ/sciadv.adv1492_sm.pdf"
python -B transfer.py "$AZ" "$DATA"
python -B counts.py "$AZ"
python -B exposure.py
python -B graph.py
python -B -m unittest test_azd
```

The scripts verify existing files by default. Add `--write` to generate new outputs. The graph reader takes S8C at the outer edge of the colored outline. The visible point means showed a consistent offset of about 2.5 pixels with the outline midpoint and agree within a pixel at its edge. All groups received the same correction. In S9 the reader traces the filled bars near both edges. We adapted the workbook measurements and read plotted means from the two Science Advances studies above, both [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The new chart and calculations are ours. See also [chemical data sources](../../ephx2/DATA.md).
