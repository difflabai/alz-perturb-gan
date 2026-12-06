# How much daily function does adding memantine preserve?

In moderate to severe Alzheimer’s, two independent 24-week add-on trials found a cognitive benefit from memantine. The daily-function effect was smaller and less consistent. Among people already taking donepezil, the immediate-release trial found 1.4 points less average decline on the 54-point ADCS-ADL19. With extended-release memantine added to a stable cholinesterase inhibitor, the adjusted difference was 0.7 points (95% CI −0.3 to 1.8). Both arms declined on average in both trials. These data support a modest symptomatic benefit. They leave uncertainty about how much longer an individual can manage daily activities independently. [Tariot randomized trial](https://pubmed.ncbi.nlm.nih.gov/14734594/) · [MEM-MD-50, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC3680656/)

| At 24 weeks | Immediate release versus placebo | Extended release versus placebo |
|---|---:|---:|
| Daily-function change, memantine and placebo | −2.0 and −3.4 | −0.7 and −1.3 |
| Severe Impairment Battery change, memantine and placebo | +0.9 and −2.5 | +2.7 and +0.3 |
| Discontinued for adverse events | 15/203 and 25/201 | 34/341 and 21/335 |

The reported adjusted extended-release cognitive difference was 2.6 SIB points (95% CI 1.0 to 4.2). The trial used last observation carried forward. About four in five people completed it. Daily function was a secondary endpoint there and a co-primary endpoint in the earlier trial. Adverse-event discontinuation in the extended-release safety population was 37 more per 1,000 (95% CI 5 fewer to 79 more). The two formulations have independent placebo comparisons and different background treatment. A preference between formulations would require a direct comparison. [Efficacy and safety populations](https://pmc.ncbi.nlm.nih.gov/articles/PMC3680656/) · [Absolute differences](clinical.csv)

### How often did several abilities worsen together?

A post hoc analysis restricted two trials to people with MMSE 5–19 on donepezil 10 mg/day. At 24 weeks, 23/263 taking memantine and 50/245 taking placebo had substantial cognitive decline together with deterioration in daily function and global status. That is 117 fewer per 1,000 (unadjusted 95% CI 56 to 178 fewer). The threshold was at least four ADAS-Cog or five SIB points of cognitive decline plus any decline on the other two measures. This subgroup reuses participants from the earlier trial. In the independent 52-week DOMINO-AD factorial trial, assignment to memantine improved the Bristol Activities of Daily Living Scale by an average 1.5 points (95% CI 0.3–2.8), below its prespecified 3.5-point threshold for clinical importance. This comparison pooled both donepezil assignments. Starting memantine gave a first-year nursing-home placement hazard ratio of 0.92 (95% CI 0.58 to 1.45). An effect on placement remains unresolved. A separate 433-person add-on trial enrolling milder disease found no significant differences in the prespecified primary or secondary outcomes. [Worsening definition and counts](https://doi.org/10.1186/alzrt160) · [DOMINO-AD function](https://pubmed.ncbi.nlm.nih.gov/22397651/) · [DOMINO-AD placement](https://discovery.ucl.ac.uk/id/eprint/1474126/) · [Mild-to-moderate add-on trial](https://pubmed.ncbi.nlm.nih.gov/18288936/)

### How did the earlier trial forecast the later one?

The primary v17 forecast was 2.23 points of daily-function benefit, above the later trial’s upper confidence limit of 1.8. The historical empirical comparator forecast 2.15. Carrying forward the earlier estimate gave 1.4, and halving it gave 0.7. On SIB, v17 forecast 3.41 points against 2.6 observed. The daily-function anchor had a benefit-to-SE ratio of 1.96, below the 2.25–6.76 range of the 11 historical pairs from three cholinesterase inhibitors. Even varying the earlier input across its approximate 95% interval produced v17 daily-function predictions of 2.10–2.61. The extrapolation makes this a poor basis for promising functional benefit. The estimated between-trial change in daily-function benefit was −0.7 points (approximate 95% CI −2.45 to +1.05). [All predictions](scored.csv) · [Input sensitivity](forecasts.csv) · [Between-trial contrasts](shifts.csv)

### Reproduce the comparison

The four historical checkpoints use the original ALZ Unified v17 primary and challenger settings and seeds 22 and 251 on ParticleGAN 0.16.2. Forecasts were committed before scoring the later-trial estimates. Some published results were visible during study selection. Run these commands from the repository root in the reference Python 3.11 environment. [Protocol](PROTOCOL.md) · [Earlier inputs](anchors.json) · [Later sources](later.json) · [Checkpoint receipts](checkpoints.csv)

```sh
python -m pip install -r research/patient_outcomes/requirements.txt scipy==1.16.0
python research/verify_formulation.py --check-pypi
python research/treatment_setting/freeze.py
python research/treatment_setting/score.py
python research/treatment_setting/clinical.py
```
