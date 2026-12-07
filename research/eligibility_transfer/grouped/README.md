# Memantine tolerability across trials and formulations

In the 24-week extended-release trial, 34/341 on memantine and 21/335 on placebo stopped because of adverse events. That is 37 more discontinuations per 1,000 (95% interval 5 fewer to 79 more). Dizziness accounted for five discontinuations on memantine and zero on placebo. Participants had moderate-to-severe disease and were taking a cholinesterase inhibitor. Memantine improved the Severe Impairment Battery by an adjusted 2.6 points compared with placebo (1.0–4.2). The estimated difference in everyday function on ADCS-ADL19 was 0.7 points (−0.3 to 1.8). These outcomes support separately weighing cognition, function and tolerability. [Grossberg et al., Figure 1 and Tables 2–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC3680656/)

At the same 24-week horizon, the source trial of immediate-release memantine on stable donepezil reported 15/202 versus 25/201 discontinuations due to adverse events. In a descriptive comparison, the extended-release trial's crude risk ratio was 2.66 times the source trial's ratio (approximate 95% CI 1.19–5.95). Each trial randomized against its own placebo. The source and target differed in recruitment, dose, release formulation and background cholinesterase inhibitors. A head-to-head comparison would be needed to attribute the difference to formulation. [Tariot et al., safety population](https://jamanetwork.com/journals/jama/fullarticle/198033) · [Grossberg et al., study limitations](https://pmc.ncbi.nlm.nih.gov/articles/PMC3680656/) · [Matched follow-up calculation](compare_periods.py)

## What the model learned from the source arms

In all four replays, changing the treatment label changed the continuous generator output, but zero of 4,096 paired draws crossed the event threshold in either direction. The old binary result therefore reflects loss of arm information at the threshold. The new model learned the distribution of event fractions among 16 people sampled from one source arm. The expected fraction equals that arm's original event proportion. The 4,096 training quantiles encode the published counts and add no participants. [Design](PROTOCOL.md) · [Source counts](../source.csv) · [Source contrasts for every seed](source_fidelity.csv)

The grouped model recovered 56–57% of the source difference across the two primary seeds. It missed the direction of the extended-release trial’s observed difference. Predicting equal risks came closer in that trial. Shrinking the source log risk ratio halfway toward zero came closest in the original mild-to-moderate trial. The primary did not pass the combined source and external criteria. An observed event count and a model's arithmetic error in one trial cannot establish comparative clinical effectiveness. [All forecasts, including the challenger](external_scores.csv) · [Observed arm differences and intervals](trial_effects.csv)

## Calibration to each external control arm

All figures are events per 1,000 intervention participants during the respective study follow-up. The observed intervention rates were 59.9 in MEM-MD-12 and 99.7 in MEM-MD-50. Each prediction uses that trial's measured control proportion. Errors are absolute. The primary and challenger results use their two original ALZ seeds. [Initial external population](../external.csv) · [Additional trial](second_trial.csv)

| Method | MEM-MD-12 forecast | Absolute error | MEM-MD-50 forecast | Absolute error |
| --- | ---: | ---: | ---: | ---: |
| Equal risks | 78.7 | 18.8 | 62.7 | 37.0 |
| Source counts | 47.0 | 12.9 | 37.4 | 62.3 |
| Half the source log risk ratio | 60.8 | 0.9 | 48.4 | 51.3 |
| ParticleGAN, binary threshold | 78.7 | 18.8 | 62.7 | 37.0 |
| ParticleGAN, binary continuous mean | 76.8 | 16.9 | 61.2 | 38.5 |
| ParticleGAN, grouped mean | 62.0 | 2.1 | 49.4 | 50.3 |

## Reproduction

Use the environment documented in the [original comparison](../README.md#reproduce-the-result). Each fit checks the latest published wheel, replays the original hard counts and verifies both the paired binary diagnostics and group-fraction fit. The scoring command reads the external arms only after fitting. The additional comparison was selected from published literature. [Formulation](../../replication_priorities/inputs/formulation.json)

```sh
for setting in primary challenger; do
  for seed in 22 251; do
    .venv-eligibility/bin/python research/eligibility_transfer/grouped/fit_grouped.py "$setting" "$seed"
  done
done
python3 research/eligibility_transfer/grouped/score_grouped.py
python3 research/eligibility_transfer/grouped/compare_periods.py second_trial.csv
```
