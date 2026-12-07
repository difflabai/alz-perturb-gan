# What is the relapse risk when an antipsychotic is stopped after an Alzheimer’s patient responds?

Among Alzheimer’s patients whose psychosis had responded to pimavanserin, **14 of 59 assigned to withdrawal and 6 of 57 assigned to continue 34 mg had a documented relapse** by the HARMONY interim cutoff. The estimated time-to-relapse hazard ratio for continuation was 0.47 (95% CI 0.18–1.21). This was a post hoc dose-specific subgroup of an early-terminated trial. The all-dementia primary analysis had 28/99 versus 12/95 relapses and a hazard ratio of 0.35 (0.17–0.73). It includes participants from this subgroup. [Alzheimer subgroup, table 2 and figure 3](https://acadia.com/en-us/pdf/healthcare-professionals/scientific-publications/congress-materials/2022_AAIC_Cummings_HARMONY_ADP_ES_Pos.pdf) · [HARMONY primary trial](https://doi.org/10.1056/NEJMoa2034634)

HARMONY required improvement at both eight and twelve weeks before randomization. Relapse could reflect worsening clinical symptoms, hospitalization, use of another antipsychotic, or stopping for lack of efficacy. The result concerns symptom recurrence among responders. It provides no evidence of preserved memory or slowed progression of Alzheimer’s disease. In the US the pimavanserin indication covers hallucinations and delusions associated with Parkinson’s disease psychosis. The prescribing information carries a boxed warning on increased mortality in older people with dementia-related psychosis. [HARMONY endpoint](https://pubmed.ncbi.nlm.nih.gov/34289275/) · [US prescribing information](https://www.accessdata.fda.gov/drugsatfda_docs/label/2026/207318s016lbl.pdf)

## How much extra risk is compatible with the counts?

The reduced-minus-continued difference was **+13.2 events per 100** (two-sided 95% interval −0.7 to +26.7). The one-sided 95% upper limit was **24.5 extra events per 100**. The counts cannot exclude ten additional documented relapses per 100. The tolerances are illustrative. These score intervals cover the documented binary outcome under binomial sampling and omit uncertainty due to incomplete observation. [Arm counts](target.csv) · [Newcombe intervals](effects.csv) · [Tolerance checks](tolerances.csv)

Only 18 withdrawal and 22 continuation participants completed week 26 without relapse. Respectively, 6 and 5 discontinued before week 26 and 21 and 24 were still being followed at the cutoff. The reported 23.7% and 10.5% are documented fractions with unequal time at risk. Assigning every possible week-26 result to those 27 and 29 participants permits differences from −37.7 to +59.0 per 100 in the efficacy set. The trial’s time-to-event analysis draws on partial follow-up. A reliable fixed 26-week risk difference would need additional information. [Subgroup disposition](https://acadia.com/en-us/pdf/healthcare-professionals/scientific-publications/congress-materials/2022_AAIC_Cummings_HARMONY_ADP_ES_Pos.pdf) · [Assumptions](followup.csv) · [Missing-event sensitivity](followup_sensitivity.csv)

## Could an earlier trial predict the reduced-course risk?

ADAD enrolled Alzheimer’s patients who had responded to risperidone for psychosis or agitation/aggression. In the first 16 weeks after randomization, 24/40 who stopped versus 23/70 who continued had a relapse. The target uses a different drug and symptom definition, with follow-up planned for up to 26 weeks and cut short for many participants. [ADAD randomized withdrawal](https://doi.org/10.1056/NEJMoa1114058)

Each method received the earlier arm counts and the observed continued-course count in the target trial. The target reduced-course arm was excluded from fitting and calibration. All publications were already available and had been inspected. The numerical predictions were committed before scoring. The public ALZ Unified v17 settings were fitted separately per source arm with ParticleGAN 0.16.2, 3,000 updates and seeds 22 and 251. The training data contained only treatment assignment and documented events. [Analysis plan](PROTOCOL.md) · [Earlier trial counts](development.csv) · [Frozen forecasts](https://github.com/difflabai/alz-perturb-gan/blob/cf166171eb51e4e409fc72f9c0fe2d13e1948889/research/replication_priorities/shorter_course/forecasts.csv)

| Forecast | Reduced-course risk | Error (percentage points) | Brier score |
| --- | ---: | ---: | ---: |
| No incremental effect | 11.2% | 12.52 | 0.1967 |
| Earlier odds ratio | 27.5% | 3.74 | 0.1824 |
| Half the earlier log odds ratio | 17.9% | 5.79 | 0.1843 |
| Earlier absolute difference | 37.9% | 14.14 | 0.2010 |
| ParticleGAN primary | 27.0% | 3.22 | 0.1820 |
| ParticleGAN challenger | 26.2% | 2.50 | 0.1816 |

The challenger forecast 26.2% documented relapse after withdrawal, compared with 23.7% observed and 27.5% using the earlier trial’s empirical odds ratio. Both model settings had smaller point errors than the simple forecasts. For the challenger versus the empirical odds ratio, the Brier difference was −0.00078 (conditional 95% interval −0.00330 to +0.00243). The data do not establish a predictive advantage or identify who can safely stop treatment. [Target scores](scores.csv) · [Paired differences in Brier score](brier_contrasts.csv)

For the odds-based forecasts, we applied the source odds ratio (reduced versus continued) to the target continued-course risk. Count estimates used a Jeffreys half-event correction. Model forecasts used the mean of the two seeds’ continuous risks after correction for eightfold enrichment of source events. The Brier comparison intervals hold the forecasts and target comparator count fixed and vary the reduced-arm event probability over its exact binomial interval. Each disease contributes one independent target trial. The scoring and tolerance analyses assess trial-group averages. [Baseline and model formulas](forecast.py) · [Change in the observed risk difference across trials](transport.csv)

## Does the finding hold across pimavanserin doses?

The sponsor also reported 123 Alzheimer responders across doses. Documented relapse was 22.6% after withdrawal and 13.1% with continuation, with a time-to-relapse hazard ratio of 0.62. Applying the unchanged source models to the reported 13.1% comparator risk gave 30.6% and 29.8% for withdrawal. Halving the earlier log odds ratio gave 20.7%, closest to the reported 22.6%. The model’s small point advantage in the 34 mg subgroup did not survive including the other seven participants. This analysis uses the sponsor’s rounded percentages and overlaps the primary subgroup. [Sponsor data filed with the SEC, slide 9](https://www.sec.gov/Archives/edgar/data/1070494/000119312521362806/d276846dex992.htm)

This post hoc sensitivity uses the reported continued-arm probability directly and leaves the earlier-trial contrasts fixed. [Six forecast errors](alternative_scores.csv)

## Reproduction

Run from the repository root in the shared treatment environment with SciPy installed. The fit command checks the current published ParticleGAN wheel, its digest and the ALZ formulation. The remaining commands reproduce the held-out comparison, tolerance checks and follow-up sensitivity offline. [Training environment](../risk_readout/README.md) · [Shared formulation](../inputs/formulation.json)

```sh
root=research/replication_priorities
study="$root/shorter_course"
for setting in primary challenger; do
  for seed in 22 251; do
    python3 -B "$root/clinical_events/train_arms.py" enriched "$setting" "$seed" --data-dir "$study" --check-pypi || exit 1
  done
done
python3 -B "$study/forecast.py"
python3 -B "$study/score.py"
python3 -B "$study/followup.py"
python3 -B "$study/alternative.py"
```
