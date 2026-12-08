# What happens to nursing-home placement when someone already taking donepezil stops?

**In community-dwelling people with moderate-to-severe Alzheimer’s already taking donepezil, an extra year of continued treatment delayed permanent placement for some.** At one year the pooled trial estimated 20 placements per 100 assigned to continue and 37 per 100 assigned to stop. The excess on stopping was 17 per 100 (95% interval 6–28). About six people would have to continue for one additional person to remain placement-free at that point, with an interval of roughly four to seventeen. Death before placement was censored. Prescribers chose subsequent treatment after week 52, and actual later treatment was unrecorded. These data support discussing a first-year benefit when ongoing treatment is tolerated. [DOMINO-AD, Tables 2–3](https://doi.org/10.1016/S1474-4422(15)00258-6) · [Printed landmark estimates](published_landmarks.csv)

![First-year placement risks in the memantine groups and how the stop-minus-continue difference changed through year four](placement.png)

## Does starting memantine replace that benefit?

The trial randomized 295 community-dwelling patients across four groups. All had taken donepezil for at least three months, including 10 mg daily for the preceding six weeks, and scored 5–13 on the standardized Mini-Mental State Examination (SMMSE). Assigned treatment lasted 52 weeks. The table gives the printed Kaplan–Meier risks. The numbers at risk at month 12 are smaller than the randomized denominators because placements and censoring remove people from the risk set. [Trial design and placement results](https://pubmed.ncbi.nlm.nih.gov/26515660/) · [Risk sets](at_risk.csv)

| Assigned strategy | Randomized | At risk at month 12 | Estimated placement by month 12 |
| --- | ---: | ---: | ---: |
| Stop donepezil alone (A) | 73 | 34 | 37% |
| Stop donepezil and start memantine (B) | 76 | 32 | 37% |
| Continue donepezil alone (C) | 73 | 42 | 21% |
| Continue donepezil and start memantine (D) | 73 | 45 | 20% |

The direct switch (B) had 16 more placements per 100 at one year than continuing donepezil alone (C). An approximate interval from the rounded independent arm intervals spans −0.3 to +32.6 points. The study therefore gives little support for treating a switch as equivalent protection. Adding memantine to continued donepezil (D vs C) gave a difference of −1 point, with a wide approximate interval of −15.4 to +14.0. These exploratory pairwise contrasts have no adjustment for multiple comparisons. The published pooled memantine difference was −1 point (95% interval −12 to +10). [Direct randomized comparisons](clinical_choices.csv) · [Published factorial analyses](published_landmarks.csv)

Across the randomized year, continuing donepezil improved average cognition by 1.9 SMMSE points relative to withdrawal (95% CI 1.3–2.5) and reduced impairment on the Bristol Activities of Daily Living Scale by 3.0 points (1.8–4.3). The study’s respective clinically important differences were 1.4 and 3.5. Memantine had smaller favorable main effects on both scales. The trial found no clear difference in serious adverse events or deaths between treatment groups. Participants already tolerated donepezil. These estimates do not describe adverse effects on first starting it. In the separate AD2000 trial of milder Alzheimer’s disease, estimated institutionalization at three years was 42% with donepezil versus 44% with placebo. [Randomized cognition and function outcomes](https://doi.org/10.1056/NEJMoa1106668) · [AD2000](https://pubmed.ncbi.nlm.nih.gov/15220031/) · [NICE guidance on treatment review](https://www.nice.org.uk/guidance/ng97/chapter/Recommendations)

## What did ParticleGAN predict?

We trained on the first-year monthly curves of **146 people randomized without memantine**, then applied the forecasts to **149 different people randomized to start it**. Each of the two source arms supplied twelve monthly changes in placement risk. Those changes describe correlated intervals. The study remained a single trial. All curves, rounded tables and overall findings were public and visible during design. Numeric predictions were committed before extracting and scoring the complete reserved curves. [Protocol](PROTOCOL.md) · [Source steps](source_steps.csv) · [Frozen predictions](predictions.csv) · [Reserved steps](reserved_steps.csv)

The primary two-seed ensemble predicted a 16.3-point first-year difference among people starting memantine. The held-out curve gave 16.7. It underestimated absolute risk in both arms, predicting 32.0% after stopping and 15.7% with continuation. The observed risks were 36.9% and 20.2%. Matched seeds in the two ALZ settings yielded identical archived arrays in the primary experiment. The two final seeds gave monthly first-year gap errors of 2.63 and 2.04 percentage points. Reusing the observed source curve was closest to the exact gap at month 12. Averaging errors across the year gave a different result. [Arm predictions and decisions](landmarks.csv) · [Across all months and checkpoints](scores.csv)

| Source-only forecast | Mean absolute monthly gap error, year one | Predicted gap at month 12 | Predicted gap at month 48 |
| --- | ---: | ---: | ---: |
| ParticleGAN, keep each arm’s rate later | 2.28 points | +16.3 | +29.1 |
| ParticleGAN, common rate after month 12 | 2.28 points | +16.3 | +7.0 |
| Replay source steps, keep each arm’s rate later | 6.52 points | +16.6 | +24.1 |
| Replay source steps, common rate after month 12 | 6.52 points | +16.6 | +5.8 |
| Same source curve for both arms | 7.50 points | 0.0 | 0.0 |
| Measured in memantine groups | — | +16.7 | −5.3 in figure, −10 in printed table |

**The model did not learn the timing of placements throughout the year.** Its final generated months spanned only 5.4 to 6.9 across both arms and seeds, despite a training range of 1–12. Conditioning on early or late months therefore reused draws from the middle of the year. A constant observed rate per arm gave 2.75 points of first-year error in a post-scoring check, within half a point of the learned model. Smoothing the source rates over the nearest three or six months gave 8.77 and 6.02 points. Twelve correlated errors cannot establish a precise performance advantage. [Generated support](generated_support.csv) · [Smoothing comparisons](smoothing.csv)

We then fitted 16 additional models with the calendar fixed in advance to two periods, months 1–6 and 7–12. Each arm supplied six observed increments per period. The final primary ensemble predicted a 16.9-point year-end gap but its monthly error rose to 6.10 points. The empirical two-period rule gave 5.94. The challenger gave 6.21. Enforcing coverage of both periods did not improve the treatment decision on these patients. This follow-up was designed after seeing the held-out curves. [Fixed-period scores](fixed_period_scores.csv) · [Individual forecasts](fixed_period_forecasts.csv)

## How much of the benefit persisted?

At months 24 and 36, the observed gaps among participants starting memantine were +13.5 and +3.2 points. Both primary seeds incorrectly forecast a gap above ten points at month 48. Using a common post-year-one rate reduced the model’s monthly gap error in years 2–4 from 20.23 to 5.45 points. Applying the same assumption to the observed source rates gave 4.74. Even after supplying the actual month-12 risks as a new starting point, the respective errors were 19.56, 5.63 and 4.77 points. Good first-year performance does not support selecting an individual for withdrawal or promising long-term prevention. [Landmarks](landmarks.csv) · [Anchored and original forecasts](scores.csv)

An earlier delay can matter even if the final risks converge. The area between the held-out memantine curves corresponds to **0.75 additional months free of recorded placement through year one and 2.89 through year four** for continued donepezil. The primary model forecast 1.05 and 10.30 months. The separate pooled donepezil panel in the same figure gave 3.70 months through year four across both memantine assignments. A published reanalysis of the same trial estimated 108 additional days (95% CI −23 to +240). These estimates censor death. The study reported 66 deaths before placement and 26 after. Counting death as an event or a competing risk reportedly gave consistent conclusions, without numeric sensitivity estimates. Neither endpoint measures days alive at home or caregivers’ preferences about placement. [Step-integrated and monthly results](placement_free.csv) · [Pooled panel](pooled_check.csv) · [Published restricted-mean analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC7844593/)

The original trial reported 26 first-year placements among 146 assigned to continue and 46 among 149 assigned to stop. The first-year hazard ratio for stopping was 2.09 (1.29–3.39). The comparison after month 12 was 0.89 (0.58–1.35), among people still at risk. The first-year split was chosen after evidence that the hazards changed over time. Month-48 risk sets contained only five people in B and four in D. In B the figure jumps from 75.9% to 80.7% at the right border, while Table 2 reports 76%. We retained both readings. Nineteen of twenty group-by-landmark figure readings were within 0.6 points of the printed values. Table 2’s month-48 upper confidence bound for C is printed below its estimate and was excluded from interval calculations. The pooled month-48 difference in Table 3 was −1 point (95% interval −14 to +13). [Figure–table audit](figure_table_audit.csv) · [Source publication](https://doi.org/10.1016/S1474-4422(15)00258-6)

## Replay

Use the [ALZ environment](../replication_priorities/risk_readout/requirements.txt) with NumPy, pandas, SciPy, Matplotlib, Pillow and Poppler. Training verifies the current PyPI wheel, the installed ParticleGAN files and the canonical ALZ formulation. All original and fixed-period fits used release 0.16.2, Unified v17, 3,000 updates per fit and two seeds. Default commands verify the committed outputs. Run from this directory.

```sh
python -B source.py /tmp/domino-placement.pdf source
python -B forecast.py
python -B source.py /tmp/domino-placement.pdf reserved
python -B score.py
python -B published.py /tmp/domino-placement.pdf
python -B comparisons.py
python -B smoothing.py
python -B periods.py
python -B verify.py /tmp/domino-placement.pdf
python -B figure.py
```

For one fresh array-by-array refit, use `python -B fit.py A primary 22`. Add `--period first` or `--period second` for a fixed-period fit. Checks use a second full-page raster rendering for uniquely identifiable landmarks, an alternate nearest-draw selection and survival-product calculation for final predictions, and both trial tables and the pooled panel. [Independent checks](verify.py) · [Raster measurements](raster_check.csv)
