# How often did adverse effects lead people to stop a higher dose of donepezil?

Over 24 weeks, 26 of 157 people assigned to 10 mg donepezil and 9 of 154 assigned to 5 mg stopped because of adverse events. That is **10.72 additional discontinuations per 100** on the higher dose (95% CI 3.72 to 17.86). The development study used the same doses with rapid escalation over a 12-week observation period. Its difference was 5.67 per 100. Both dose and time on treatment matter when communicating this risk. [FDA study 301, PDF page 39](https://www.accessdata.fda.gov/drugsatfda_docs/nda/97/020690Orig1s000rev.pdf#page=39) · [FDA study 302, page 76](https://www.accessdata.fda.gov/drugsatfda_docs/nda/97/020690Orig1s000rev.pdf#page=76)

**The separate 23 mg decision has a functional outcome as well as a harm outcome.** Among people with moderate to severe Alzheimer disease already tolerating 10 mg, the safety analysis found 179/963 stopped for adverse events after escalation to 23 mg, compared with 37/471 continuing 10 mg. The excess was 10.73 per 100 (95% CI 7.10 to 14.06). By week 4, the counts were already 122/963 and 20/471. The randomized participant-flow population records 182/981 versus 39/486, an excess of 10.53 per 100. The two analyses cover overlapping people and use their respective denominators. At 24 weeks, the 23 mg group had a 2.2-point advantage on the Severe Impairment Battery. Average daily-function scores fell 1.2 points in both arms and the overall clinician-plus-caregiver global rating showed no clear advantage. A separate Japanese trial in severe disease estimated a 0.0-point cognitive advantage (95% CI −1.7 to 1.8). [Safety analysis, table 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC3126705/) · [Randomized flow](https://clinicaltrials.gov/study/NCT00478205?tab=results) · [Efficacy and function](https://pmc.ncbi.nlm.nih.gov/articles/PMC3068609/) · [Japanese trial](https://doi.org/10.3233/JAD-151149)

Starting donepezil addresses a different question. In a trial of 431 people with Alzheimer disease, the estimated probability of remaining in the study without clinically evident functional loss at 48 weeks was 51% on donepezil and 35% on placebo. That comparison supports discussing preservation of function during treatment. The escalation trials leave added daily-life benefit uncertain while documenting additional discontinuations. [One-year randomized functional study](https://pubmed.ncbi.nlm.nih.gov/11502917/)

## Predictions in US study 302

| Forecast | Active risk | Comparator risk | Predicted difference per 100 | Mean arm error per 100 | Brier difference ×10,000 (95% interval) |
|---|---:|---:|---:|---:|---:|
| Source trial counts | 10.13% | 4.46% | +5.67 | 3.91 | 0 (reference) |
| Halfway to pooled risk | 8.71% | 5.88% | +2.83 | 3.94 | +9.13 (-7.64 to +24.97) |
| ParticleGAN, ordinary sampling | 9.81% | 1.46% | +8.35 | 5.56 | +10.69 (-1.53 to +30.26) |
| ParticleGAN, enriched sampling | 9.28% | 4.27% | +5.02 | 4.43 | +6.07 (+0.26 to +13.72) |

The event-enriched model predicted 5.02 additional discontinuations per 100 in study 302. Using the earlier trial counts gave 5.67, and both underestimated the observed 10.72. The ordinary model came closer to the dose difference at 8.35, while assigning the lower-dose arm only a 1.46% risk. Its average arm error was worse. The enriched model also scored worse than the source counts on the paired comparison. These results give no basis for choosing a higher dose for an individual.

The Brier score measures squared error in the two arm probabilities with equal weight per arm. Negative differences favor the forecast over direct use of the source counts. The paired difference is linear in the two target risks. Its reported interval propagates 97.5% exact Clopper–Pearson intervals for each target arm, giving at least 95% joint coverage under the binomial model. This conditions on the fixed forecasts and uses available outcome counts. It does not account for model selection, source-trial sampling or differential follow-up. The observed treatment difference has an unadjusted 95% Newcombe interval. The evaluation outcomes were public when the comparison was designed. [Observed effects](effects.csv) · [All scores, settings and readouts](scores.csv)

## Reproduce the comparison

Both transport settings use the released ParticleGAN 0.16.2 and the shared ALZ Unified v17 configuration. Train each randomized arm separately using source counts only, preserving the original two-condition architecture. Enriched sampling represents each source event eight times and each nonevent once. Dividing the generated odds by eight before averaging the two seed forecasts returns them to the original sampling scale. The primary readout is the proportion of positive draws. Each arm fit uses 3,000 updates and 4,096 draws. Clinical denominators count trial participants. [Protocol fixed before training](PROTOCOL.md) · [Development counts](development.csv) · [Evaluation counts](evaluation.csv) · [ALZ configuration](../inputs/formulation.json) · [Training dependencies](../risk_readout/requirements.txt)

From the repository root, the first command reproduces all scores offline. With the pinned training dependencies installed, the loop refits every member and checks each saved forecast and the current PyPI release.

```sh
python3 -B research/replication_priorities/clinical_events/evaluate.py
for sampling in ordinary enriched; do
  for setting in primary challenger; do
    for seed in 22 251; do
      python3 -B research/replication_priorities/clinical_events/train_arms.py "$sampling" "$setting" "$seed" --check-pypi || exit 1
    done
  done
done
```
