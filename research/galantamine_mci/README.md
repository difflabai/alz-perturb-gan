# Does starting galantamine during mild cognitive impairment delay dementia?

Two randomized trials enrolled people with memory impairment whose daily activities remained sufficiently intact for a diagnosis of mild cognitive impairment (MCI). Neither demonstrated a delay in progression to dementia on its primary time-to-event test. Neither found a difference in activities of daily living at 12 or 24 months. Among people assigned galantamine, 21% and 23% stopped because of adverse events, compared with 9% and 10% on placebo. The results weigh against starting galantamine for dementia prevention in this population. [Study 1 sponsor report](https://yoda.yale.edu/wp-content/uploads/2023/02/nct00236574.pdf) · [Study 2 sponsor report](https://yoda.yale.edu/wp-content/uploads/2023/02/nct00236431.pdf) · [Trial publication](https://pubmed.ncbi.nlm.nih.gov/18322263/)

![Documented dementia diagnoses, published two-year risk estimates and discontinuation because of adverse events in both trials.](progression.png)

## Why the event count and the trial endpoint give different answers

Both trials compared oral galantamine, titrated to 16–24 mg/day, with placebo. Progression meant a global Clinical Dementia Rating rising from 0.5 to at least 1. The sponsor reports distinguish 995 and 1,062 randomized participants, 990 and 1,058 in the safety sets, 898 and 1,019 in the efficacy sets, and 894 and 1,009 contributing to the reported conversion counts. Alzheimer’s biomarkers were not required. The following differences subtract placebo from galantamine. [Study 1, pp. 1–2](https://yoda.yale.edu/wp-content/uploads/2023/02/nct00236574.pdf) · [Study 2, pp. 1–2](https://yoda.yale.edu/wp-content/uploads/2023/02/nct00236431.pdf)

| Trial | People with documented conversion, galantamine and placebo | Difference per 100, 95% CI | Published 24-month estimates, galantamine and placebo | Primary log-rank p |
| --- | --- | --- | --- | ---: |
| GAL-INT-11 | 59/442 and 83/452 | −5.01 (−9.79 to −0.21) | 22.9% and 22.6% | 0.146 |
| GAL-INT-18 | 86/498 and 107/511 | −3.67 (−8.50 to +1.19) | 25.4% and 31.2% | 0.619 |

The count denominator retains people whose follow-up ended before month 24. A missing later diagnosis therefore looks the same as remaining free of dementia. The trial used Kaplan–Meier estimates to account for censoring and a log-rank test over the full follow-up. The horizon estimates alone do not reproduce that test. An illustrative rule requiring five fewer diagnoses per 100 selects Study 1 using the documented counts and Study 2 using the published two-year percentages. A clinical decision based on that threshold would depend on how follow-up was analyzed. [Trial publication](https://pubmed.ncbi.nlm.nih.gov/18322263/) · [Differences, intervals and threshold decisions](results.json)

Pooling the documented events reproduces the published review's Mantel–Haenszel odds ratio of **0.74 (95% CI 0.58–0.94)** across 1,903 participants. In a sensitivity analysis, eight additional diagnoses among treated participants, with placebo counts held fixed, would bring the upper interval limit to or above 1 under every allocation of the eight between trials. It would take 23 additional treated diagnoses in Study 1 or 19 in Study 2 to erase each trial's crude point advantage. Those are hypothetical events. Adverse-event withdrawal exceeded placebo by 12 and 13 percentage points, and nausea affected 30% versus 13% and 29% versus 9%. Stopping medication and stopping assessment can occur on different dates. Individual follow-up is needed to determine how many diagnoses, if any, went unobserved. [Published pooled comparison, analysis 26.1](https://pmc.ncbi.nlm.nih.gov/articles/PMC11536474/) · [Sensitivity calculations](score.py)

An exploratory check shows how much follow-up the two summaries would have to omit. If the reported count denominators were the initial Kaplan–Meier risk sets, every arm had a single unstratified curve, and the same events and 24-month cutoff were used, at least **184 and 84** people in the two Study 1 arms, and **159 and 168** in Study 2, would have to be censored before the last event to produce the published rounded percentages. For a given number censored, moving all censoring before all events gives the largest possible risk. The code checks this exact upper limit and constructs a sequence attaining each rounded value. Actual risk sets, censor dates, deaths and reasons for loss would be required to attribute any bias. [Calculation](score.py) · [Independent event-sequence checks](verify.py)

## What changed for participants?

In MCI, the primary cognitive measure (ADAS-cog adapted for MCI) showed no clear treatment difference at either 12 or 24 months. Global function on CDR Sum of Boxes favored galantamine in Study 1 at both visits. Study 2 did not reproduce that finding. Daily activity on ADCS-ADL/MCI showed no difference in either study. The figure and thresholds above describe progression to a global CDR of 1 or more. They cannot establish preservation of memory or independent living. [Study 1](https://yoda.yale.edu/wp-content/uploads/2023/02/nct00236574.pdf) · [Study 2](https://yoda.yale.edu/wp-content/uploads/2023/02/nct00236431.pdf)

The safety figures depend on how long investigators traced participants. The original double-blind reports recorded 13 deaths among 1,026 treated participants and one among 1,022 on placebo. A regulator-published product document reports **14 versus 3** in the window through 30 days after stopping treatment, **34 versus 20** in the retrieved two-year analysis, and **56 versus 46** over the full retrieval period. These windows overlap. The 1.4% and 0.3% printed alongside the two-year relative risk in the journal abstract match 14 and 3. The two-year counts instead imply 3.3% versus 2.0% of the original safety populations, an excess of 1.36 per 100 (Newcombe 95% CI −0.04 to +2.81). The product document reports a two-year relative risk of 1.70 (1.00–2.90), p=0.051. Vital status was found for 98.3% of participants at 24 months. The 2010 journal correction adds a funding acknowledgement. [Regulatory document, PDF p. 11](https://boletin.anmat.gob.ar/septiembre_2014/Dispo_6630-14.pdf#page=11) · [US label, section 5.8](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=694ea1a5-153a-4145-9910-a0a1dc4ddbcc) · [Vital-status retrieval study](https://clinicaltrials.gov/study/NCT00297414) · [Original publication](https://pubmed.ncbi.nlm.nih.gov/18322263/) · [Journal correction](https://doi.org/10.1212/WNL.0b013e3181f980e3)

**Established Alzheimer’s dementia changes the decision.** In a different trial of mild-to-moderately severe Alzheimer’s dementia, mean MMSE fell 1.41 versus 2.14 points and daily function on the Disability Assessment for Dementia fell 8.16 versus 10.81 points on galantamine versus placebo. These differences of 0.73 and 2.65 points favor slower decline. Both outcomes used last observation carried forward, with 906 people per arm. Mean drug exposure was about 16 months. The trial stopped early after an interim mortality analysis, and 32% completed the trial. The registered death endpoint through two years recorded 33/1,024 versus 56/1,021 (hazard ratio 0.58, 95% CI 0.37–0.89). The MCI prevention trials concern an earlier population and a different treatment decision. [Randomized trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC3937252/) · [Registered outcomes](https://clinicaltrials.gov/study/NCT00679627?tab=results)

## What did the model add?

We trained on Study 1's two arm counts, froze the forecasts, then extracted Study 2's exact counts. Headline results from these published trials were already known. Four fits used the current ParticleGAN 0.16.2 wheel, the ALZ Unified v17 formulation, two seeds and two transport settings. At all three saved checkpoints, both variants gave identical positive-draw fractions in the two arms within each fit. These are arm-level forecasts for a documented diagnosis. They contain no individual prognostic features. [Protocol](PROTOCOL.md) · [Frozen forecasts](forecasts.json) · [Full score decomposition](results.json)

| Forecast | Study 2 Brier loss ↓ | Error in the between-arm difference, per 100 ↓ |
| --- | ---: | ---: |
| Study 1 arm-specific rates | 0.15545 | 1.34 |
| Study 1 pooled rate for both arms | 0.15574 | 3.67 |
| Primary ParticleGAN | 0.15494 | 3.67 |
| Challenger ParticleGAN | 0.15763 | 3.67 |

The primary predicted 17.54% in both arms, closer to the overall 19.13% observed than the roughly 15.89% forecast from Study 1. That explains its lower participant-level error. The forecast from the two observed arm rates was more accurate about the treatment difference. Predicting equal risks would not have recovered the five-per-100 count advantage even in the source trial. These results support retaining the observed arm rates and reporting censoring and harm explicitly. [Forecasts](forecasts.json) · [Individual-observation score check](verify.py)

The next discriminating analysis would use the last observed CDR, treatment-stop date, death date and follow-up reason for each randomized person. Reproduce both trial risk sets, specify death as a competing event, and compare two-year progression under several explicit risks after withdrawal. Report everyday function at the same time and retain group assignment after discontinuation. The published retrieval collected vital status. A later cognitive assessment still needs a documented source. The individual records for both trials are listed by the YODA Project. [Study 1 data](https://yoda.yale.edu/clinical-trial/nct00236574-a-randomized-double-blind-placebo-controlled-trial-to-evaluate-the-efficacy-and-safety-of-galantamine-in-patients-with-mild-cognitive-impairment-mci-clinically-at-risk-for-development/) · [Study 2 data](https://yoda.yale.edu/clinical-trial/nct00236431-a-randomized-double-blind-placebo-controlled-trial-to-evaluate-the-efficacy-and-safety-of-galantamine-in-patients-with-mild-cognitive-impairment-mci-clinically-at-risk-for-development/)

## Reproduce

Use the shared trainer dependencies with SciPy 1.16.0, statsmodels 0.15.0, Matplotlib 3.10.9, Poppler and Pandoc. [Trainer requirements](../replication_priorities/risk_readout/requirements.txt) Run the following from this directory. Refitting compares every generator, critic and prior array, final draw, and saved readout with the archived values.

```sh
python -B sources.py /tmp/galantamine-trials --download
python -B forecast.py
python -B score.py
python -B verify.py
python -B figure.py
for variant in primary challenger; do
  for seed in 22 251; do
    python -B fit.py "$variant" "$seed"
  done
done
```
