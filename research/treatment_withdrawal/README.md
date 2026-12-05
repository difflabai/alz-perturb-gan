# What happens when an established Alzheimer’s treatment is withdrawn?

Continuing donepezil preserved more cognition and daily function over a year in community-dwelling people with moderate-to-severe Alzheimer’s disease who had already been taking it. A separate six-week galantamine withdrawal experiment also favored continuation on average. An initiation model overestimated that short-term difference. The directly randomized outcomes carry more weight for a continuation decision. [DOMINO-AD](https://doi.org/10.1056/NEJMoa1106668) · [FDA galantamine review, section 3.3](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2001/21-169_Reminyl_medr_P3.pdf#page=7)

## A held-out galantamine withdrawal trial

GAL-USA-5 rerandomized prior galantamine users from the US sites of GAL-INT-2. Of 32 assigned to continued treatment and 39 to withdrawal, 31 and 39 completed. At six weeks the mean ADAS-Cog change among observed cases was −0.9 points with continuation and +1.4 with withdrawal, giving a −2.3-point difference. The FDA table provides no uncertainty interval for this contrast. Its designated primary comparison was between participants switched to placebo and those who had always received placebo. GAL-USA-11 linked withdrawal to the prior dose and was excluded from scoring. [FDA source table and allocation](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2001/21-169_Reminyl_medr_P3.pdf#page=7) · [Both withdrawal experiments](https://pubmed.ncbi.nlm.nih.gov/21707533/)

| Forecast from initiation trials | Predicted difference, ADAS-Cog points | Distance from observed −2.3 |
| --- | ---: | ---: |
| No benefit | 0.00 | 2.30 |
| Pooled study median | −2.74 | 0.44 |
| Galantamine median with shrinkage | −2.82 | 0.52 |
| ALZ Unified v17 primary | −3.02 | 0.72 |
| ALZ Unified v17 challenger | −3.02 | 0.72 |

Removing Rockwood 2001, the GAL-INT-2 parent trial, left eight initiation studies for fitting, two of them for galantamine. The two model seeds per setting are repeated fits on those same studies. This single held-out comparison gives no estimate of performance across clinics or of benefit for an individual. [Parent trial](https://doi.org/10.1136/jnnp.71.5.589) · [Disjoint development set](development.csv) · [Predictions and errors](scored.csv)

## What matters over a year?

- **Living at home.** DOMINO-AD randomized 295 community-dwelling participants in a factorial trial of continuing donepezil and starting memantine. Across 52 weeks, continuing donepezil yielded an average 1.9-point advantage on the SMMSE (95% CI 1.3–2.5) and 3.0 points less impairment on the BADLS daily-function scale (1.8–4.3). The trial’s prespecified minimum important differences were 1.4 and 3.5 points respectively. A secondary, time-split analysis found more nursing-home placements during the first year after withdrawal (HR 2.09, 95% CI 1.29–3.39). In the next three years the HR was 0.89 (0.58–1.35). This follow-up concerns the same participants. [Randomized comparison](https://doi.org/10.1056/NEJMoa1106668) · [Placement and timing](https://pubmed.ncbi.nlm.nih.gov/26515660/)
- **Already in institutional care.** A separate blinded discontinuation pilot randomized 40 residents with moderate-to-severe Alzheimer’s disease. Clinician-rated worsening occurred in 28.6% with continuation and 36.8% with withdrawal. The odds ratio for worsening on withdrawal was 1.58 (95% CI 0.38–6.55). That interval permits large effects in either direction. [Institutional-care trial](https://pubmed.ncbi.nlm.nih.gov/26482056/)
- **Longer-term galantamine.** After a year of galantamine, a separate withdrawal trial found greater premature discontinuation for any reason after switching to placebo (HR 1.76, 95% CI 1.10–2.81). Time to at least four points of ADAS-Cog deterioration was uncertain (HR 1.66, 0.78–3.54). The short FDA trial recorded no deaths and few serious events. Decisions about ongoing treatment still require the person’s tolerability and functional trajectory. [Longer galantamine trial](https://pubmed.ncbi.nlm.nih.gov/21606568/) · [Short-trial safety](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2001/21-169_Reminyl_medr_P3.pdf#page=7)

## Reproduce the withdrawal analysis

After removing overlapping parent trials, four new checkpoints reproduce the independent development-only forecasts. Both settings and seeds use ParticleGAN 0.16.2 with the byte-identical ALZ Unified v17 formulation. The prediction stage runs without access to withdrawal outcomes. A separate scorer reads the observed arm summaries. The panel was chosen retrospectively. [Design and exclusions](PROTOCOL.md) · [Measured arm values and study sources](withdrawal.csv) · [Configuration](../patient_outcomes/formulation.json) · [Pinned environment](../patient_outcomes/requirements.txt)

From the repository root, run the following commands in the pinned environment.

```sh
python -B research/treatment_withdrawal/models.py
python -B research/treatment_withdrawal/compare.py freeze
python -B research/treatment_withdrawal/compare.py score
git diff --exit-code -- research/patient_outcomes research/treatment_withdrawal
```

Use `models.py --refit` to retrain the four saved checkpoints from initialization.
