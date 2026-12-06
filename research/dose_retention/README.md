# Does the starter rivastigmine patch preserve the same global benefit as the higher dose?

In the Japanese randomized trial of people with mild-to-moderate Alzheimer’s disease, 152/267 placebo recipients, 166/269 receiving the 4.6 mg/24 h patch and 168/270 receiving 9.5 mg/24 h maintained or improved their clinician global rating at week 24. This includes unchanged scores and incorporates caregiver information. The efficacy analysis carried the last observation forward. The three arms randomized 288, 284 and 287 people. [Trial, tables 3–6](https://pmc.ncbi.nlm.nih.gov/articles/PMC3199883/)

The lower-minus-higher difference was **−0.5 percentage points** (95% CI −8.7 to +7.6). The higher-minus-placebo difference was +5.3 points (−3.0 to +13.5). Dividing the two estimated placebo improvements gives 90% retention, but the higher-dose improvement itself is poorly determined. The approximate 95% confidence set for the ratio spans the whole real line. These data leave clinical equivalence unresolved.

For actual improvement, 57/269 on the lower patch and 59/270 on the higher patch improved, compared with 41/267 on placebo. On the co-primary cognitive scale, the adjusted placebo differences were −0.8 ADAS-J Cog points (95% CI −1.7 to 0.0) and −1.2 (−2.1 to −0.4). Nausea affected 3/282 and 20/287 patch recipients, while early discontinuation due to adverse events was 13.8% and 11.8%, respectively. The US label uses 4.6 mg/24 h for initiation and ordinarily titrates to 9.5 mg/24 h if tolerated. These global scores give little reason to change that decision rule. [Trial safety and cognition](https://pmc.ncbi.nlm.nih.gov/articles/PMC3199883/) · [US prescribing information](https://www.accessdata.fda.gov/drugsatfda_docs/label/2024/022083s028lbl.pdf) · [Additional measured outcomes](additional_contrasts.csv)

## What could the two observed doses predict?

Only comparator and higher-dose counts entered training. The two binary coordinates record inclusion in the endpoint analysis and a documented favorable outcome. Separate arm fits used ParticleGAN 0.16.2, the shared ALZ Unified v17 formulation, 3,000 updates and seeds 22 and 251. Each model generated 4,096 pairs. We pooled generated counts across seeds and used the favorable proportion among included draws. Linear interpolation assumes benefit grows in proportion to dose between the two measured anchors. A plateau assumes the lower dose already delivers the higher-dose rate. Both assumptions were fixed before model fitting.

| Input | Dose assumption | Lower-dose forecast | Error (percentage points) |
| --- | --- | ---: | ---: |
| Observed anchors | linear | 59.49% | 2.22 |
| Observed anchors | plateau | 62.22% | 0.51 |
| Observed anchors | log odds | 59.52% | 2.19 |
| Observed anchors | comparator | 56.93% | 4.78 |
| ParticleGAN | linear | 59.18% | 2.53 |
| ParticleGAN | plateau | 62.83% | 1.12 |

Copying the observed higher-dose rate had the smallest point error. The two transport settings gave the same probabilities. The difference in per-person log loss between the model and the observed plateau was +0.00021 (conditional 95% interval -0.00123 to +0.00174, smaller favors the model). The interval reflects sampling uncertainty of the held-out arm. [All frozen forecasts and both scores](scores.csv) · [Pairwise loss uncertainty](loss_differences.csv) · [Training receipts and curves](fits)

## Independent study

In IDEAL, 169/278 placebo, 182/248 on 9.5 mg/24 h and 179/260 on 17.4 mg/24 h maintained or improved their 24-week ADCS-CGIC rating. The lower dose in IDEAL was the higher dose in Japan. IDEAL also used a different global rating instrument. It provides a check on extrapolating the dose response across settings. [IDEAL trial](https://doi.org/10.1002/gps.1788) · [FDA global-rating table, PDF page 78](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2007/022083s000_MedR_P1.pdf#page=78)

When the measured external comparator and higher-dose rates were available, the best simple rule was **external higher-dose plateau**, with an absolute error of 4.54 percentage points. Carrying over the index model’s linear and plateau increments gave errors of 10.34 and 6.70 points, respectively. This was a retrospective check with no refitting. The plateau transfer was added after the index forecasts had been scored. [External predictions and errors](external_scores.csv) · [What was available when each rule was defined](PROTOCOL.md)

Giving each rule the same two index arms and the external comparator, the observed linear, plateau and log-odds forecasts missed the lower-dose rate by 10.03, 7.30 and 10.00 percentage points. ParticleGAN reduced the plateau error from 7.30 to 6.70 points. The observed linear rule was more accurate than the model under the linear assumption (10.03 versus 10.34 points). This comparison was added after examining the external results. [Forecasts with matched inputs](external_scores.csv)

## Interpreting the retained fraction

For observed comparator, lower- and higher-dose rates C, L and H, the descriptive ratio is (L−C)/(H−C). The criterion for retaining a chosen fraction f is L−fH−(1−f)C ≥ 0. This uses the shared comparator once. We report pointwise Wilson-based intervals for these linear contrasts, a conservative simultaneous band from three exact binomial intervals and a Fieller confidence set for the ratio. The 50%, 80% and 100% thresholds are illustrative. These trials were not designed to establish the thresholds as noninferiority margins. If all excluded participants could have had either outcome, the sample lower-minus-higher contrast ranges from -6.0 to +5.2 percentage points. Those bounds address endpoint coverage and omit sampling uncertainty. [Contrast intervals](contrasts.csv) · [Ratio uncertainty](ratio_limits.json) · [Method for linear contrasts](https://www.sciencedirect.com/science/article/pii/S0167947308004623)

## Reproduce

Use the [clinical response replication environment](../clinical_response_replication/README.md). Run the following from the repository root.

```sh
python -B research/verify_formulation.py --check-pypi
python -B research/dose_retention/anchor.py prepare
python -B research/dose_retention/anchor.py freeze
python -B research/dose_retention/evaluate.py
python -B research/dose_retention/sensitivity.py
python -B research/dose_retention/external.py freeze
python -B research/dose_retention/external.py score
```

To retrain one arm in a separate checkout, run `python -B research/dose_retention/anchor.py fit higher primary 22` after preparing the two anchor tables. In the external input files, a divisor of 100 converts a published percentage, while a participant-count denominator converts a published count. [Trial anchor counts](anchors.csv) · [Held-out lower-dose counts](lower.csv) · [Additional trial counts](additional.csv)
