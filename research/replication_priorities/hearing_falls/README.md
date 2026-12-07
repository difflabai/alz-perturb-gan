# Did hearing care reduce falls?

In ACHIEVE, 977 adults aged 70–84 with untreated hearing loss and without substantial cognitive impairment were randomized to hearing aids and audiological counselling or health education. Over three years the hearing-care group reported an average of 1.45 falls per person, compared with 1.98 for education. The adjusted difference was **0.54 fewer falls per person** (95% CI 0.31 to 0.77 fewer). Injurious falls also decreased by an estimated 0.33 per person (0.17 to 0.49 fewer). Participants recalled events over the previous year and knew their allocation. Falls were a prespecified exploratory outcome. The year-specific analyses were post hoc. [ACHIEVE falls analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC12203021/)

## Could one recruitment cohort predict the other?

We fit the two treatment arms using the 238 participants recruited through the ARIC study. Among the 739 separately recruited community participants, 96/370 assigned to hearing care and 123/369 assigned to education reported at least one fall in year one. That gives **7.39 fewer documented fallers per 100 people randomized** (unadjusted 95% CI 0.80 to 13.89 fewer). This retrospective check uses two cohorts from the same trial. [Source counts](development.csv) · [Evaluation counts](evaluation.csv) · [Observed difference](effects.csv)

| One-year forecast | Hearing care | Education | Difference in percentage points |
|---|---:|---:|---:|
| Observed in community recruits | 25.95% | 33.33% | −7.39 |
| Direct ARIC frequencies | 17.50% | 26.27% | −8.77 |
| Ordinary ParticleGAN, primary setting | 18.59% | 26.22% | −7.63 |

ParticleGAN came within 0.24 points of the observed treatment difference. It underestimated the frequency in both arms by about seven points. Its arm-weighted Brier score was 0.2124, compared with 0.2132 using ARIC frequencies. Other sampling and training settings gave mixed results against that baseline. [All settings and scores](scores.csv)

Year-one falls data were available for 925/977 participants. The reported counts and rounded percentages allow 107 assignments of the follow-up denominators across the four study groups. Among community recruits, comparing only observed participants gives 8.56–9.91 fewer fallers per 100. Allowing every missing participant either outcome gives **2.79–16.06 fewer per 100 randomized**. This range describes missing observations within the sample. Sampling uncertainty is separate. [Original table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC12203021/#T1) · [Follow-up sensitivity](sensitivity.csv)

Hearing care improved communication and may help reduce falls in this population. A separate ACHIEVE analysis of 956 participants found a three-year difference of 0.00 SD in measured lower-extremity performance (95% CI −0.14 to 0.14) and 0.01 SD in grip strength (−0.06 to 0.08). Effects on daily independence and dementia prevention remain open. [Physical function study](https://pubmed.ncbi.nlm.nih.gov/42054408/) · [Cognition and communication](../hearing_care/README.md)

## Reproduction

From the repository root, run the following to verify the stored results and refit each trial arm with source counts alone. The training loop uses ParticleGAN 0.16.2 and the shared ALZ Unified v17 formulation, with 3,000 updates per fit. The evaluation outcomes were public during study design. [Configuration](../inputs/formulation.json) · [Training dependencies](../risk_readout/requirements.txt)

```sh
root=research/replication_priorities
data="$root/hearing_falls"
python3 -B "$root/clinical_events/evaluate.py" --data-dir "$data"
python3 -B "$data/missing.py"
for sampling in ordinary enriched; do
  for setting in primary challenger; do
    for seed in 22 251; do
      python3 -B "$root/clinical_events/train_arms.py" "$sampling" "$setting" "$seed" --data-dir "$data" --check-pypi || exit 1
    done
  done
done
```
