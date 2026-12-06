# What is the relapse risk when risperidone responders stop treatment?

Among people with Alzheimer’s disease whose psychosis or agitation had responded to 16 weeks of risperidone, 24/40 who switched to placebo relapsed over the next 16 weeks, compared with 23/70 who continued. The difference was **27.1 additional people with a documented relapse per 100 withdrawn** (unadjusted 95% CI 7.8–44.0). The trial’s time-to-relapse hazard ratio was 1.94 (95% CI 1.09–3.45). This makes recurrence a material part of a supervised discontinuation decision after a documented response. The trial cannot establish a long-term survival or daily-function advantage. [ADAD randomized trial](https://doi.org/10.1056/NEJMoa1114058)

People with baseline hallucinations had 13/17 relapses after withdrawal and 10/26 with continuation, an absolute excess of 38.0 percentage points (95% CI 7.6–59.3). Without baseline hallucinations the counts were 11/23 and 13/44, an excess of 18.3 points (−5.4 to 40.6). These exploratory estimates leave considerable uncertainty about differences in drug effect across subgroups. During the later withdrawal period, 13/27 people switched to placebo relapsed versus 2/13 continuing treatment. That comparison concerns people who remained eligible and cannot count as an independent replication. [ADAD symptom analysis, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC5378647/) · [Secondary estimates](secondary.csv)

The earlier training trial evaluated a different antipsychotic, haloperidol, in outpatients who had responded during up to 20 weeks of treatment. Eight of ten with follow-up relapsed after withdrawal, against four of ten with continued treatment over 24 weeks. Extrapyramidal signs increased during open treatment. ADAD was too small to compare mortality reliably. The US risperidone label carries a boxed warning about increased mortality in elderly people with dementia-related psychosis. Use of a short-term recurrence estimate in a longer-term care discussion requires accounting for that harm and the original symptom burden. [Haloperidol pilot](https://pubmed.ncbi.nlm.nih.gov/21845596/) · [Risperidone boxed warning](https://www.accessdata.fda.gov/drugsatfda_docs/label/2025/020272s088%2C020588s074%2C021444s060lbl.pdf#page=10)

## What the earlier trial contributed

All four ParticleGAN fits used the earlier trial alone. The table gives their frozen forecasts and the performance after receiving outcomes from eight participants in each later-trial arm. Every possible random selection of those pilot participants was weighted by its exact probability. Evaluation used the other participants. Brier loss measures error in forecasting individual binary outcomes and RMSE measures error in the difference between arm risks. Lower values are better. Both metrics describe a single historical trial. [Frozen risks](priors.csv) · [Evaluation protocol](PROTOCOL.md)

| Method | Earlier forecast, reduced / continued | Brier loss | Risk-difference RMSE, percentage points |
|---|---:|---:|---:|
| ALZ primary | 73.8% / 41.5% | 0.24898 | 19.15 |
| ALZ challenger | 73.8% / 42.9% | 0.24913 | 19.11 |
| Earlier arms separately | 77.3% / 40.9% | 0.24953 | 19.32 |
| Earlier arms pooled | 59.5% / 59.5% | 0.25147 | 21.11 |
| Pilot only | — | 0.25838 | 24.19 |

The primary model narrowly cleared both prespecified comparisons in this single trial. Independent replication would be needed before relying on its advantage. Giving four historical observations of weight to each arm was a design choice. In an additional comparison on the same held-out records, the primary forecast left fixed had Brier loss 0.24346 against 0.24898 after updating. The corresponding risk-difference errors were 6.79 and 19.15 percentage points. Incorporating this small pilot added enough variability to worsen both measures. In other trials a fixed forecast may fail if the population, regimen or endpoint changes. [All pilot sizes and borrowing weights](validation.csv) · [Matched comparison with the fixed forecast](updating.csv)

The clinical risk intervals use the actual later-trial data. Simulated pilot allocations, seeds and generated draws add no independent clinical observations. The margin table shows the upper limit of the observed contrast against several tolerances. Its five-per-100 threshold is illustrative. [Observed contrast](clinical.csv) · [Tolerance thresholds](margins.csv)

## Reproduction

The two variants follow the ALZ Unified v17 settings for 3,000 updates with seeds 22 and 251, using ParticleGAN 0.16.2. Each study has a commit containing the earlier-trial fits and forecasts before scoring. These publications were public at study selection. Replay from the repository root in the reference Python 3.11 environment.

```sh
python -m pip install -r research/patient_outcomes/requirements.txt scipy==1.16.0
python research/verify_formulation.py --check-pypi
python research/medication_reduction/forecast.py freeze
python research/medication_reduction/score.py
python research/medication_reduction/clinical.py
python research/medication_reduction/additional.py
```

To refit in a separate checkout, run `python research/medication_reduction/forecast.py fit VARIANT SEED` for each combination of `primary` and `challenger` with 22 and 251, then replay. [Earlier counts and sources](earlier.csv) · [Later counts and sources](later.csv)
