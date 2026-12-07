# Does speed training preserve everyday function?

The Iowa Healthy and Active Minds Study randomized 681 primary-care patients aged 50 or older. At one year, the group assigned to ten hours of on-site speed training plus four hours of booster training had lower adjusted odds of reporting an additional difficulty with instrumental activities of daily living than the group assigned to ten hours of supervised crossword puzzles (odds ratio 0.45, P = 0.044). This compares two training packages with different contact time. The self-reported functional result gives neither an absolute benefit nor an estimate of dementia incidence. [Functional outcome](https://journals.sagepub.com/doi/10.1177/0898264314550715) · [Randomized arms and training time](https://bmjopen.bmj.com/content/1/2/e000218)

The independent PACT trial enrolled 7,600 people. It compares computerized training with cognitively stimulating computer activities and uses blinded assessment of clinically diagnosed mild cognitive impairment or dementia at three years. As of December 7, 2026, the registry lists estimated primary completion on January 31, 2028 and has no posted results. To update the prevention conclusion, use the prespecified randomized comparison and its uncertainty for that clinical endpoint. Record the components and losses to follow-up. Keep everyday functioning and any dementia-specific effect distinguishable from the composite. [PACT registry](https://clinicaltrials.gov/study/NCT03848312) · [Published design](https://pmc.ncbi.nlm.nih.gov/articles/PMC10312210/)

## Would the archived forecasts change a choice?

At a 2.5-point minimum benefit the primary spread model selected none of the three training arms. All three arms crossed the threshold on the observed crude claims fractions. Censoring and selection into linked claims limit the meaning of that discrepancy for dementia prevention.

| Forecast | Mean decision loss per 1,000 |
| --- | ---: |
| Observed source odds ratio | 0.66 |
| Half the source log odds ratio | 1.45 |
| No treatment contrast | 9.93 |
| Binary ParticleGAN, primary | 9.93 |
| Binary ParticleGAN, challenger | 9.93 |
| Within-class spread ParticleGAN, primary | 5.26 |
| Within-class spread ParticleGAN, challenger | 5.22 |

Lower values indicate better agreement with decisions based on the observed group risks. The table averages across hypothetical minimum benefits from 0 to 10 percentage points. Loss is measured in event equivalents per 1,000 people, using equal weight across thresholds and intervention arms. These analyst-selected scenarios score the earlier study only. The independent trial outcomes above were never fed into the forecasts. [Frozen sensitivity analysis](PROTOCOL.md) · [All arm decisions and thresholds](decisions.json)

Run `python3 -B decisions.py` from this directory to verify the decision table. Run `python3 -B registry.py` to compare the dated trial extract with the current registry. A change requires checking what the trial posted. [Registry extract](registry.json)
