# How much time did donanemab add before a sustained change in dementia stage?

TRAILBLAZER-ALZ 2 enrolled 1,736 people with early symptomatic Alzheimer’s disease and amyloid and tau pathology. In the combined tau population, the published curves imply **31 additional days before sustained worsening of dementia stage over 76 weeks**, averaged across participants. Among those analyzed for this endpoint, 186 of 805 receiving donanemab and 288 of 844 receiving placebo progressed. The trial reported a hazard ratio of 0.63 (95% CI 0.51–0.77). Worsening required a higher Clinical Dementia Rating global stage than at baseline on two consecutive visits. [Trial report and Figure 3F](https://jamanetwork.com/journals/jama/fullarticle/2807533)

The decision in this population is whether slowing decline justifies the burden and risks of treatment. The trial used IV infusions every four weeks and scheduled brain MRI monitoring. Imaging abnormalities involving edema or effusion occurred in 24.0% on donanemab and 2.1% on placebo. Fifty-two cases on donanemab were symptomatic. The stage endpoint does not specify when a person lost a particular daily activity. The trial separately reported 1.70 points less decline in instrumental activities of daily living at week 76 (95% CI 0.84–2.57). [TRAILBLAZER-ALZ 2, Tables 2 and 3](https://jamanetwork.com/journals/jama/fullarticle/2807533)

## Days before the first event

| Follow-up window | Treatment days | Comparison days | Difference in days |
| --- | ---: | ---: | ---: |
| First half | 250.7 | 243.0 | 7.7 |
| Second half | 211.9 | 188.4 | 23.5 |
| Full follow-up | 462.6 | 431.4 | 31.3 |

For each arm, we integrated the published event-free probability over the specified window. Everyone contributes to the average from randomization. The later half includes the chance of already having had an event in the first half. On a four-times finer grid the full-window difference was 31.18 days. Left and right rectangles on the main grid gave a range of 28.67 to 33.84 days for the difference. Moving the traces one vertical pixel each in opposite directions would change it by up to 2.36 days. These checks describe numerical sensitivity. Estimating a confidence interval for the mean time difference requires accounting for sampling and censoring. [Area calculations](areas.csv)

The 76-week trace reads 25.6% progressing on donanemab and 36.5% on placebo, consistent with the plateaus near 26% and 36% in Figure 3F. Raw event fractions are 23.1% and 34.1%. The curves account for censoring and require continued assessments to confirm a stage change. Differences in timing of visits, follow-up and confirmation can affect the estimate. The paper’s months-saved analysis compared changes in rating-scale scores in the low/medium tau group. That analysis uses a different endpoint and population.

## Could the first half predict the second?

We froze numeric forecasts at the midpoint before tracing later follow-up. The published results and plots were already available and had been viewed. Each arm supplied eight early hazard increments. These are repeated measurements of a single trial curve. Both ParticleGAN settings used the same ALZ Unified v17 formulation, ParticleGAN 0.16.2, 3,000 updates and seeds 22 and 251. A third forecast applied the earlier ADAD trial’s fitted rate relative to its early mean. The corresponding simple transfer used that trial’s observed change in hazard across halves. [Protocol](PROTOCOL.md) · [Frozen forecasts](https://github.com/difflabai/alz-perturb-gan/blob/cb6165ee56d3f5119b6909ca513901992a206aa2/research/replication_priorities/time_before_event/forecasts.csv) · [Historical inputs](https://github.com/difflabai/alz-perturb-gan/tree/5a92ec3a83f27a7e7627f5db4b57e801d36701df/research/event_free_time)

| Forecast | Arm error (percentage points) | Forecast gain (days) | Absolute gain error (days) |
| --- | ---: | ---: | ---: |
| Mean of all eight early intervals | 1.56 | 24.18 | 0.66 |
| Mean of four recent intervals | 3.11 | 26.82 | 3.29 |
| No future events | 6.48 | 18.03 | 5.50 |
| Weibull from early follow-up | 24.25 | 42.57 | 19.05 |
| Transfer of observed historical rates | 3.54 | 24.45 | 0.93 |
| ParticleGAN primary | 3.55 | 17.91 | 5.62 |
| ParticleGAN challenger | 3.92 | 18.30 | 5.23 |
| Transfer of historical ParticleGAN rates | 1.75 | 17.77 | 5.76 |

The constant hazard from all eight early intervals gave the smallest errors on both measures. Its estimate of 24.2 later-half days was close to the measured 23.5. None of the three ParticleGAN forecasts beat every simple comparator on both measures. The decision rule therefore gives no reason to prefer the model for extrapolating this trial. Differences in absolute days across diseases depend on the event and follow-up window. [Scores](scores.csv)

## Reproduction

Run from the repository root in the shared training environment with pandas and Pillow. Figure extraction verifies the original image digest and also accepts a local copy through `--image`. The figure coordinates and endpoint definitions are in the design file. The training command checks the installed package against the current PyPI wheel and the ALZ settings against the pinned formulation. [Study design](design.json) · [Training environment](../risk_readout/README.md) · [Formulation](../inputs/formulation.json)

```sh
study=research/replication_priorities/time_before_event
python3 -B "$study/read_curve.py" early
for setting in primary challenger; do
  for seed in 22 251; do
    python3 -B "$study/fit_hazards.py" "$setting" "$seed" --check-pypi || exit 1
  done
done
python3 -B "$study/forecast.py"
python3 -B "$study/read_curve.py" later
python3 -B "$study/read_curve.py" dense
python3 -B "$study/score.py"
```
