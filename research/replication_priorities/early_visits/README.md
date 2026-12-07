# How much of the donanemab effect was measurable at one year?

At week 52 in the combined TRAILBLAZER-ALZ 2 population, participants assigned to donanemab declined **0.56 fewer CDR-SB points** on average than those assigned to placebo. The FDA figure shows about 1.1 points of decline on treatment and 1.7 on placebo. The exact difference printed in the NICE appraisal slide is more precise than reading those two curves. CDR-SB combines cognition and everyday function. Both groups declined. [NICE appraisal, slide 18](https://www.nice.org.uk/guidance/gid-ta11221/documents/1#page=18) · [FDA Figure 2, page 14](https://www.accessdata.fda.gov/drugsatfda_docs/label/2025/761248s004lbl.pdf#page=14)

| Measure and visit | Reported difference favoring donanemab | Estimate from scaling the week-76 difference by duration |
| --- | ---: | ---: |
| CDR-SB, week 24 | 0.31 points | 0.22 points |
| CDR-SB, week 52 | 0.56 points | 0.48 points |
| CDR-SB, week 76 | 0.70 points | 0.70 points |
| iADRS, week 24 | 1.19 points | 0.92 points |
| iADRS, week 52 | 2.27 points | 2.00 points |
| iADRS, week 76 | 2.92 points | 2.92 points |

By week 52, 68% of follow-up time had elapsed and 80% of the final CDR-SB difference was present. The corresponding fraction for iADRS was 78%. These six observations come from one trial. Its repeated visits and correlated outcomes do not supply six independent treatment comparisons. Most radiographic edema events occurred within the first 24 weeks in this trial, which matters when weighing the earlier clinical difference against harms. [Trial report](https://jamanetwork.com/journals/jama/fullarticle/2807533) · [FDA safety results, section 5.1](https://www.accessdata.fda.gov/drugsatfda_docs/label/2025/761248s004lbl.pdf)

The week-52 historical result was 0.08 points above the duration-scaled same-trial estimate and 0.38 points above the frozen ParticleGAN forecast of 0.177 for TRAILBLAZER-ALZ 7. The same-trial estimate uses the later result from these participants. The new trial enrolls people with both amyloid and alpha-synuclein pathology. Its week-52 outcome will test how much benefit carries over to that population. [Frozen prospective comparison](../prospective/README.md) · [Distances for all methods](historical_distances.csv)

The input contains the six annotated treatment differences from slide 18. CDR-SB uses the mixed model for repeated measures and iADRS uses the prespecified spline analysis. Both columns use fewer points of decline as the positive direction. Reproduce the table from the repository root with `python3 research/replication_priorities/early_visits/evaluate.py`. [Transcription](visits.csv) · [Calculations](timecourse.csv)
