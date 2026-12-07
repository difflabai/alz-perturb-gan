# Does memantine tolerability carry from moderate–severe to milder Alzheimer’s disease?

The later 24-week trial found no detectable advantage of adding memantine to a stable cholinesterase inhibitor on cognition, global change or activities of daily living in mild-to-moderate Alzheimer’s disease. In the moderate-to-severe trial on stable donepezil, both groups lost everyday function. The adjusted decline on the ADCS-ADL19 was 2.0 points with memantine versus 3.4 with placebo. Differences between trials include overlapping MMSE eligibility (5–14 and 10–22) and the allowed background drugs. These trials cannot locate an individual treatment cutoff. [Tariot trial, Table 2](https://jamanetwork.com/journals/jama/fullarticle/198033) · [Porsteinsson trial](https://pubmed.ncbi.nlm.nih.gov/18288936/)

Tolerability was the forecast target. In the source safety population, 15/202 memantine and 25/201 placebo recipients stopped because of an adverse event. One additional participant randomized to memantine withdrew before receiving it. In the later trial, 13/217 and 17/216 stopped for this reason. That is 18.8 fewer discontinuations per 1,000 with memantine, with a 95% interval from 68.9 fewer to 30.5 more. The potential for confusion or falls matters independently of discontinuation. [Tariot safety results](https://jamanetwork.com/journals/jama/fullarticle/198033) · [Porsteinsson primary report](https://pubmed.ncbi.nlm.nih.gov/18288936/) · [Published arm-count extraction, Table E.28](https://www.ncbi.nlm.nih.gov/books/NBK556554/table/appe.tab28/)

The independent 52-week DOMINO-AD trial gives scale to the benefit in moderate-to-severe disease. Assignment to memantine averaged 1.2 more SMMSE points and 1.5 fewer BADLS impairment points across background donepezil decisions. The trial’s minimum important differences were 1.4 and 3.5. A tolerability model alone cannot justify expanding treatment to milder disease or predict preserved independence. [DOMINO-AD factorial trial](https://pubmed.ncbi.nlm.nih.gov/22397651/)

## External forecast

The model predicted 78.7 discontinuations per 1,000 memantine recipients. The later trial observed 59.9. Shrinking the source log risk ratio halfway toward zero predicted 60.8. Both ALZ settings generated identical counts across arms within each seed. Neither improved on the no-effect baseline. The point errors compare methods on one selected trial and carry no evidence of a general advantage for shrinkage. [Source counts](source.csv) · [External counts](external.csv) · [Scored forecasts](scores.csv)

| Method | Predicted events per 1,000 | Observed events per 1,000 | Absolute error per 1,000 |
| --- | ---: | ---: | ---: |
| ALZ primary | 78.7 | 59.9 | 18.8 |
| ALZ challenger | 78.7 | 59.9 | 18.8 |
| No effect | 78.7 | 59.9 | 18.8 |
| Source counts | 47.0 | 59.9 | 12.9 |
| Half log ratio | 60.8 | 59.9 | 0.9 |

Every method uses the observed external control risk. Source counts use the empirical intervention-to-control risk ratio. Half log ratio takes its square root. The published outcomes were known when choosing the comparison. The recorded training inputs and source draws precede external scoring in Git. The model has only two source arms and no patient-level covariates. [Protocol](PROTOCOL.md)

An independent 24-week extended-release memantine trial recorded 34/341 versus 21/335 discontinuations due to adverse events. The source model predicted fewer discontinuations on treatment. Cognitive and everyday-function results differed in the trial. [Grouped event rates and an additional randomized trial](grouped/README.md)

## Reproduce the result

From the repository root, install the pinned CPU-compatible environment with Python 3.11. Each fit checks the ALZ formulation digest and verifies the imported ParticleGAN 0.16.2 sources against the latest wheel listed on PyPI. Use the same two seeds, two settings and 3,000 updates in each project. Running without write flags verifies the archived outputs. [ALZ formulation](../replication_priorities/inputs/formulation.json) · [Training requirements](../replication_priorities/risk_readout/requirements.txt)

```sh
python3.11 -m venv .venv-eligibility
.venv-eligibility/bin/python -m pip install -r research/replication_priorities/risk_readout/requirements.txt
for setting in primary challenger; do
  for seed in 22 251; do
    .venv-eligibility/bin/python research/eligibility_transfer/fit.py "$setting" "$seed"
  done
done
python3 research/eligibility_transfer/evaluate.py
```
