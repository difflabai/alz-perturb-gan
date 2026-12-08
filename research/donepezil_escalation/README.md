# Does a slower increase make high-dose donepezil worthwhile?

**A four-week intermediate step reduced reported nausea in a small randomized Korean trial. Whether it helped more people finish treatment remains uncertain.** Among 351 Japanese patients with severe Alzheimer’s disease, the same four-week 15 mg step followed by 23 mg produced a 0.0-point difference in cognition versus continuing 10 mg (95% CI −1.7 to +1.8). Greater baseline impairment alone provides little support for increasing the dose to preserve cognition or independence. [Korean titration trial](https://pubmed.ncbi.nlm.nih.gov/31039806/) · [Japanese efficacy trial](https://pubmed.ncbi.nlm.nih.gov/26967222/) · [Japanese dose schedule](https://clinicaltrials.gov/study/NCT01539031)

![Korean differences in nausea and adverse-event stops compared with frozen forecasts, alongside Japanese cognitive change and the earlier international estimates. Horizontal bars show 95% intervals for the Korean comparisons and the Japanese cognitive result.](escalation.png)

## What changed when the dose rose from 10 to 23 mg?

The international trial randomized 1,467 people with moderate to severe Alzheimer’s disease already taking donepezil 10 mg. At 24 weeks the higher dose gained 2.2 more points on the 100-point Severe Impairment Battery (SIB). The post hoc subgroup with baseline MMSE of 0–16 gained 3.1 more points. Caregiver-informed global change in the full trial averaged 4.23 versus 4.29 on the seven-point CIBIC+ (lower is better, *p* = 0.179). Daily activities fell 1.2 points in both arms. Adverse events led to study exit in 182/981 assigned 23 mg and 39/486 assigned 10 mg, a difference of 10.5 per 100 (95% CI 6.9–13.8). Total study withdrawals were 30.2% versus 17.9%. Last-observation-carried-forward analyses have limits with this degree of attrition. [International report, Tables III–V](https://pmc.ncbi.nlm.nih.gov/articles/PMC3068609/) · [Registry participant flow](https://clinicaltrials.gov/study/NCT00478205?tab=results) · [Benefit](international_benefit.csv) · [Harm](international_harm.csv)

The Japanese trial selected outpatients with MMSE 1–12 who had tolerated 10 mg for at least three months. It randomized 185 to escalation and 166 to continued 10 mg. Both imported SIB estimates exceeded the Japanese upper confidence limit. Global change favored continued 10 mg numerically (+0.2 for the higher dose, published 95% CI 0.0 to 0.4, *p* = 0.080). The rounded interval endpoint and *p* value are as reported. The available Japanese results leave the effect on everyday activities unknown. [Frozen cognitive benchmarks and errors](cognitive_errors.csv) · [Japanese outcomes](japanese_outcomes.csv)

## What changed when escalation was slower?

The Korean open-label trial randomized 175 people to one of three routes to 23 mg. One group took 15 mg daily for four weeks, another alternated 10 and 23 mg during those weeks, and the third increased directly. The 12-week safety analysis included 160 people who started treatment and had a follow-up assessment. The schedules were research interventions. US labeling requires at least three months on 10 mg before 23 mg and directs people to swallow the 23 mg tablet whole. [Trial, Figure 1 and Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC6492390/) · [US label §§2.2–2.3](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=98e451e1-e4d7-4439-a675-c5457ba20975)

| Outcome | 15 mg step | Alternating step | Direct increase | Either step minus direct per 100 (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| Nausea | 5/51 | 5/55 | 13/54 | −14.6 (−28.2 to −2.9) |
| Stopped due to nausea or vomiting | 3/51 | 4/55 | 10/54 | −11.9 (−24.7 to −1.6) |
| Stopped for any adverse event | 13/51 | 19/55 | 18/54 | −3.1 (−18.6 to +11.3) |
| Completed among all randomized | 38/58 | 36/59 | 36/58 | +1.2 (−13.3 to +16.4) |

The original trial's primary outcome covered eight prespecified adverse events. At least one occurred in 42/106 versus 25/54 using the published arm totals, a difference of −6.7 per 100 (95% CI −22.4 to +9.1). Table 2 prints 22/51 and 40.0% for the alternating arm. Its header and percentage indicate 22/55. Treating the four discrepant outcomes as unknown gives a difference of −6.7 to −2.9 per 100 before sampling uncertainty. Seven people across the two slower groups and four in the direct group had serious events. [All outcomes and intervals](korean_comparisons.csv) · [Denominator sensitivity](composite_denominator.csv)

Allowing any nausea outcome for the 15 people outside the safety set still gives 4.5–20.8 fewer cases per 100 randomized to a slower schedule in this sample. The data do not identify exactly who both finished and avoided nausea. All overlaps compatible with the reported counts and reasons for stopping allow 7.4 fewer to 21.9 more such completions per 100. These are missing-data bounds. The open-label symptom reports and small sample also affect interpretation. [Participant flow](trial_flow.csv) · [Bounds](randomized_bounds.csv)

## What did ParticleGAN add?

Before accessing Korean event counts, we trained separate schedule-and-event models on label data for increasing to 10 mg over one or six weeks. The six-week data came from an open-label extension. We transferred the estimated schedule odds ratios to the international direct-escalation rate at 23 mg. Differences in dose, ascertainment, population and follow-up (24 versus 12 weeks) make this a demanding external test. The published direction of the Korean nausea result was known. [Protocol and advance criteria](PROTOCOL.md) · [Forecast freeze](https://github.com/difflabai/alz-perturb-gan/commit/535c466a53d9e39caede67dd37d7d8895588872f)

ParticleGAN forecast 7.9 fewer nausea cases per 100 with either intermediate step. Direct transfer of the observed source odds ratio forecast 8.3 fewer, against 14.6 fewer observed. All models anchored direct-escalation nausea to 11.8%, well below Korea’s 24.1%. With the observed Korean direct-arm rate supplied, ParticleGAN forecast 15.3 fewer and empirical transfer 16.1 fewer. That sensitivity uses local outcomes. Across all 12 symptom-by-arm risks, mean absolute errors were 9.9 percentage points for ParticleGAN, 8.8 for empirical transfer and 7.4 for assuming no schedule effect. The biggest practical miss was loss of appetite: the model predicted 0.4% on the intermediate schedules and 24/106 experienced it. The model missed both advancement criteria for improved accuracy. The available counts support schedule comparisons only. [Frozen forecasts](forecasts.csv) · [Scored risks](external_risks.csv) · [Comparators and checkpoints](scores.csv)

## Reproduce

Install [requirements.txt](requirements.txt) with Python 3.11. From the repository root, use the commands below to verify the published PyPI wheel and replay 16 fits with the ALZ Unified v17 formulation, both settings and seeds. The two variants returned the same forecasts. The source percentages imply several feasible integer counts. The nausea forecast from empirical transfer varied from 3.27% to 3.86% across all nine combinations. [Counts](development.csv) · [Rounding bounds](rounding.csv) · [Original and fresh draw counts](draws.csv)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=research/donepezil_escalation
cache=/tmp/donepezil-escalation
python -B "$study/fit.py" "$cache" --jobs 4
python -B "$study/predict.py" "$cache"
python -B "$study/evaluate.py" "$cache"
python -B "$study/plot.py" "$cache/escalation.png"
cmp "$cache/escalation.png" "$study/escalation.png"
```
