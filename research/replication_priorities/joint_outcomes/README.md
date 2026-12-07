# How many people had agitation relief without an adverse-event exit?

Trial 213 supports a symptom benefit of scheduled brexpiprazole in people with agitation associated with Alzheimer’s dementia. In trial 284, which used flexible dosing, the published counts permit **0.45 fewer to 8.53 more responders without an adverse-event exit per 100** assigned to brexpiprazole than to placebo. Both directions are possible even before accounting for sampling uncertainty. A responder had at least a 30% reduction on the Cohen-Mansfield Agitation Inventory at week 12, with the last observation carried forward. The analysis does not measure preservation of memory or daily function. [Trial 213, tables 2 and 3](https://doi.org/10.1001/jamaneurol.2023.3810) · [Trial 284 FDA review, table 28](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2023/205422Orig1s009MultidisciplineR.pdf#page=104)

| Trial | Assigned active / placebo | Responders in the efficacy analysis | Adverse-event stops or exits | Possible responders without such an exit, active / placebo | Possible active-minus-placebo difference per 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 213, scheduled 2 or 3 mg | 228 / 117 | 96/225 vs 30/116 | 12/226 vs 5/116 | 82–99 / 24–31 | +9.47 to +22.91 |
| 284, flexible 0.5–2 mg | 133 / 137 | 55/132 vs 48/137 | 9/133 vs 2/137 | 46–56 / 46–48 | −0.45 to +8.53 |

Trial 213 reported stopping treatment for an adverse event. Trial 284’s registry counted an adverse event as the reason for leaving the study. The two margins can overlap. Someone who stops can still count as a responder under last-observation-carried-forward scoring. We also allowed either outcome for people outside the respective analysis set. The table gives ranges consistent with the records. Conservative 95% sampling intervals for the joint difference were −7.82 to +38.27 per 100 in trial 213 and −19.33 to +27.46 in trial 284. The adjusted primary agitation estimate in trial 284 was −2.34 points (95% CI −5.49 to +0.82). Short-term agitation relief, continuing treatment, and daily independence remain separate treatment goals. [Trial 213 participant flow](https://clinicaltrials.gov/study/NCT03548584?tab=results) · [Trial 284 participant flow](https://clinicaltrials.gov/study/NCT01922258?tab=results) · [Trial 284 publication](https://pubmed.ncbi.nlm.nih.gov/31708380/)

**Forecast check.** Using trial 284’s observed response rates and trial 213’s adverse-event risks, a calculation assuming independence predicted 5.93 additional joint responders per 100. The same calculation using ParticleGAN for the historical risks predicted 5.79. Both fit inside the range the trial permits. A treatment-arm table crossing week-12 response with the reason and timing of discontinuation would allow direct scoring of both forecasts. Actual week-12 scores after stopping, when available, would also show how many retained an improvement. [Forecasts](forecasts.csv) · [Trial results and bounds](contrasts.csv)

## Reproduction

The offline scorer reads this study’s linked counts and the historical primary arm fits. ParticleGAN used the released 0.16.2 wheel and the identical ALZ Unified v17 formulation across projects, enriched sampling with correction back to the source prevalence, seeds 22 and 251 and 3,000 updates. Both forecasts receive the observed efficacy margin in the evaluation trial. The quoted sampling intervals use simultaneous exact binomial intervals across arms and allow the feasible event allocations. They address a single comparison at a time. [Analysis protocol](PROTOCOL.md) · [Sources and populations](studies.csv) · [ParticleGAN formulation and environment](../risk_readout/README.md)

From the repository root, check the stored results with the first command block. The second reproduces each source fit in the treatment environment and checks the installed release against PyPI.

```sh
root=research/replication_priorities
python3 -B "$root/joint_outcomes/evaluate.py" --fit-dir "$root/agitation_tolerability"
```

```sh
root=research/replication_priorities
for seed in 22 251; do
  python3 -B "$root/clinical_events/train_arms.py" enriched primary "$seed" --data-dir "$root/agitation_tolerability" --check-pypi || exit 1
done
```
