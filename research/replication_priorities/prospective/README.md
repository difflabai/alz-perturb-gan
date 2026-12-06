# TRAILBLAZER-ALZ 7 forecast for donanemab and one-year cognitive decline

The frozen ParticleGAN forecast is **0.1772 fewer CDR-SB points of decline** on donanemab than placebo at 52 weeks. Applying the combined-population result from the larger TRAILBLAZER-ALZ 2 study gives **0.4789**. The new trial enrolls people with early cognitive decline, a clinical feature of dementia with Lewy bodies, and evidence of both amyloid and alpha-synuclein pathology. The source studies enrolled people with early symptomatic Alzheimer’s disease. The trial will test whether estimates of slowing carry across this difference. [Trial registration](https://clinicaltrials.gov/study/NCT07589595) · [Sponsor trial page](https://trials.lilly.com/en-US/trial/721323)

The registered primary outcome is change in Clinical Dementia Rating Sum of Boxes through week 52. Positive values in this forecast mean less decline on treatment. We scaled the original model’s 78-week effect by 52/78. We scaled the adjusted 0.70-point difference from the combined population of TRAILBLAZER-ALZ 2 by 52/76. Linear accumulation of benefit is an assumption. The phase 2 same-drug benchmark is 0.2463, the empirical model predicts 0.1774, and zero benefit is also a benchmark. [Phase 3 results, Table 2](https://jamanetwork.com/journals/jama/fullarticle/2807533) · [Frozen model inputs](../manifest.json)

Score the primary randomized analysis’s adjusted mean change at week 52, placebo minus donanemab. Reverse the signs and the interval endpoints if the paper reports active minus placebo. If the adjusted contrast is unavailable, retain the pending status until an equivalent estimate is reported. Record the trial’s daily-activity and safety findings separately when published. A CDR-SB forecast alone cannot establish preservation of independent daily activity or acceptable ARIA risk.

The primary model is closer than every simple comparator only for an observed benefit strictly between approximately **0.08861 and 0.17729 points**. The empirical and neural models give nearly identical point predictions. One study with a wide interval or a rounded estimate may have little ability to distinguish them.

## Scoring after publication

The dated registry extract records recruitment status, outcome, arms, planned enrollment and estimated completion when the predictions were frozen. We checked the registry, public trial materials and publications indexed under the registration. We found no numerical results for this target. The public Git commit records the predictions before scoring. [Registry extract](trial.json) · [All locked forecasts](forecasts.csv)

Use the prespecified outcome, time point, population and effect direction above. Report the estimate, its published interval and level, source date, analysis denominators, missing follow-up, and any material protocol changes. A different estimand or an undefined ratio leaves the forecast unscored. Compare absolute errors in the stated units. The primary prediction must be strictly closer than each simple reference for a point-estimate win. The challenger is exploratory. Check whether that conclusion holds across the published interval and rounding precision. A single prospective comparison is insufficient to establish a clinical treatment rule.

From the repository root, verify the committed forecasts offline. When a matching result appears, use the same command with `--estimate VALUE` and, when available, `--interval LOW HIGH` and `--resolution INCREMENT` (for example, 0.01 for a two-decimal report). Numerical scoring writes to standard output.

```sh
python3 research/replication_priorities/prospective/evaluate.py
```
