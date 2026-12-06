# How long does continuing risperidone delay relapse in Alzheimer’s responders?

People whose psychosis or agitation improved during 16 weeks of open-label risperidone entered ADAD. Over the next 16 weeks, continuing risperidone yielded an estimated **16.1 additional days free of a trial-defined relapse** compared with switching to placebo. Most of that difference accrued in weeks 9–16. This informs the short-term risk of withdrawing a treatment that has already relieved distress.

After randomization, 23 of 70 people continuing risperidone and 24 of 40 switching to placebo relapsed. The hazard ratio for withdrawal was 1.94 (95% CI 1.09–3.45). The analysis counted death and adjudicated imminent relapse before dropout as relapses. Continuation yielded about 83.9 days free of this outcome versus 67.8 with withdrawal over 112 days. At week 16 the figure gives 65% and 38% event-free. The reported crude percentages without relapse were 67% and 40%, respectively. Censoring affects the curve estimates. [ADAD trial and Figure 2A](https://pubmed.ncbi.nlm.nih.gov/23075176/)

The mean dose during the open-label period was 0.97 mg/day. The randomized comparison applies to prior responders and addresses psychosis and agitation. It provides no evidence of preserved memory or independence. The FDA boxed warning describes increased mortality in older people with dementia-related psychosis receiving antipsychotics. These 110 randomized participants give little precision for rare harms. [Trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC3490406/) · [FDA risperidone labeling](https://www.accessdata.fda.gov/drugsatfda_docs/label/2025/020272s088%2C020588s074%2C021444s060lbl.pdf)

## When the benefit accrued

| Follow-up window | Risperidone continued, days | Switched to placebo, days | Difference, days |
| --- | ---: | ---: | ---: |
| First 8 weeks | 45.0 | 41.4 | 3.5 |
| Second 8 weeks | 39.0 | 26.3 | 12.6 |
| Full 16 weeks | 83.9 | 67.8 | 16.1 |

These values integrate event-free survival from the original treatment assignments. The second-half values include everyone in the original risk sets. Monotone bounds from the 65 transcribed landmarks put the full-window difference at 15.6 to 17.2 days. Reading 257 landmarks gives 16.14 days. These checks measure integration resolution. Individual event and censoring times would be needed to estimate sampling uncertainty directly. [Areas and bounds](areas.csv) · [Figure calibration](design.json)

## Can halfway results predict the later benefit?

The observed second-half difference was 12.6 days. The best simple forecasts on the arm curves and on the days gained were **most recent four intervals** and **all eight early intervals**, respectively. Neither ParticleGAN variant met the rule for advancement to validation in an independent trial.

| Forecast at the midpoint | Mean arm error, percentage points | Expected later gain, days | Error in gain, days |
| --- | ---: | ---: | ---: |
| ParticleGAN primary | 6.38 | 10.92 | 1.71 |
| ParticleGAN challenger | 3.65 | 11.48 | 1.15 |
| All eight early intervals | 8.49 | 12.81 | 0.18 |
| Most recent four intervals | 3.58 | 16.60 | 3.97 |
| No later events | 4.10 | 11.04 | 1.59 |
| Weibull | 5.47 | 13.50 | 0.87 |

The eight early intervals per arm are repeated observations in a single trial. The four fits had average training errors of 0.0582, 0.0585 and 0.0581 cumulative-hazard units at 300, 1,000 and 3,000 updates. Two seeds check model variation. Neither seeds nor interval counts quantify patient uncertainty. The authors had published the figures before this retrospective analysis. [Frozen forecasts](https://github.com/difflabai/alz-perturb-gan/commit/917c7d8) · [Model results](metrics.csv) · [Study protocol](PROTOCOL.md)

## Reproduce the analysis

Download the [author manuscript](https://sites.bu.edu/geriatricsfellowship/files/2014/06/06.13.14_Hoch_Relapse-Risk-after-Discontinuation-of-Risperidone-in-Alz.pdf) as `trial.pdf`, then run `pdfimages -f 12 -l 12 -png trial.pdf trial` and use `trial-000.png`. The weekly curve has a small step in the continued-treatment arm at time zero. The area starts at the post-step level. Use the pinned patient-outcomes environment. The shared training code uses **ParticleGAN 0.16.2**, the exact ALZ `unified_v17` configuration, both seeds and both transport settings. [Formulation](../patient_outcomes/formulation.json) · [Requirements](../patient_outcomes/requirements.txt)

From the repository root, regenerate the numbers from the committed curve readings and replay all fitted weights.

```sh
python -B research/replay_treatment.py
python -B research/verify_formulation.py --check-pypi
```

To check the numeric transcription, set `figure` to the image path described above and run from the study directory.

```sh
python read_figure.py "$figure" early
python read_figure.py "$figure" later
python figure_audit.py "$figure"
```
