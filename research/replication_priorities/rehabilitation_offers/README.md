# Should baseline cognition decide who receives additional exercise for Alzheimer’s?

When we required the add-on to produce at least ten extra functional successes per 100 offers, **the model recommended aerobic exercise for all 75 ADEPT participants with a baseline MMSE**. One of 76 lacked that score and defaulted to stretching and toning. The rule learned from a 30-person trial of home exercise versus usual care. The external trial gave both arms supervised activity. At week 26, 22/39 assigned aerobic exercise and 17/37 assigned stretching and toning had documented preservation of daily function. The estimated net advantage of model-directed offers over stretching and toning for everyone was **0.6 success equivalents per 100 people** (95% interval −21.4 to +21.2). The simple source frequencies made exactly the same decisions. [Source trial](https://doi.org/10.1371/journal.pone.0121478) · [ADEPT](https://doi.org/10.1371/journal.pone.0170547) · [Target counts](target_cells.csv)

The source median MMSE was 23.5 and the target median was 26. At the stricter 20-point requirement the model offered exercise to 29 people above the local median. Its net advantage over standard care was +6.9 per 100, falling to +0.2 after standardization to the target severity mix among people with a recorded score. Keeping the original source cutoff instead selected 53 people and gave −2.9 per 100. These small groups do not establish a cognitive cutoff for choosing exercise. The exercise reports also document uncertainty in memory preservation. [Policy sensitivities](policy_values.csv) · [Paired memory and function](../paired_rehabilitation/README.md)

## What happened when the frozen rules selected treatment?

| Offer rule | Offers | Added documented successes per 100 | Net difference per 100 (95% interval) |
| --- | ---: | ---: | ---: |
| standard for all | 0/76 | +0.0 | +0.0 (+0.0 to +0.0) |
| add-on for all | 76/76 | +10.5 | +0.5 (-21.5 to +21.1) |
| lower group only | 46/76 | -4.1 | -10.1 (-29.6 to +9.6) |
| source group rates | 75/76 | +10.5 | +0.6 (-21.4 to +21.2) |
| ParticleGAN primary | 75/76 | +10.5 | +0.6 (-21.4 to +21.2) |
| ParticleGAN challenger | 75/76 | +10.5 | +0.6 (-21.4 to +21.2) |

The table compares each proposed offer with standard rehabilitation for everyone. We subtract one success equivalent per ten offers as an illustrative burden. The estimate uses the original randomization and includes all target participants. We counted missing functional assessments as lacking documented success and also varied their possible clinical outcomes. The sensitivity table includes thresholds of 0, 5, 10 and 20 extra successes per 100 offers, uncertainty from sampling, and a separate check allowing missing outcomes and baseline groups to vary. Stratum-standardized estimates assess sensitivity to severity imbalance in the observed-marker population. The trials randomized programmes directly. Policy performance is an estimate from that randomization. [Original analysis plan](https://github.com/difflabai/alz-perturb-gan/blob/7d18c4bdd21b7c7d1923f21dd183aa1b1030017e/research/replication_priorities/rehabilitation_offers/PROTOCOL.md) · [Frozen source predictions](https://github.com/difflabai/alz-perturb-gan/blob/5e2a35b39bd597c75ff2a2151c6aa98d50ffbe1e/research/replication_priorities/rehabilitation_offers/forecasts.csv) · [Policy values](policy_values.csv) · [Sparse-cell interval method](PROTOCOL.md)

## Did people with poorer baseline function actually benefit more?

In an exploratory interaction check, the add-on changed documented success by −0.4 percentage points in the lower group and +20.6 in the higher group. The lower-minus-higher difference was **−21.0 points** (approximate 95% interval −60.6 to +22.5). The corresponding source-trial interaction was −48.2 points. The sample estimate changed to −1.2 points when both trials used the source MMSE cutoff. One randomized target participant lacked a baseline MMSE. Both directions of effect modification remain plausible in the external trial. These intervals combine independent severity-group risk-difference intervals and condition on the measured baseline classification. [Interaction and missing-outcome checks](interaction.csv) · [Interval method](https://www.sciencedirect.com/science/article/pii/S0167947308004623)

## What practical service did a separate randomized trial support?

For a person whose priority is a specific daily task, GREAT tested individualized practice of chosen goals in 475 people with early Alzheimer’s, vascular or mixed dementia. The adjusted participant-rated advantage at three months was **1.58 points on the 0–10 goal scale** (95% CI 1.27–1.90) and persisted at nine months. Ratings concerned the goals selected for practice. The average intervention cost was £1,736 over nine months, and the economic analysis found little evidence of a broader quality-adjusted life-year (QALY) gain. [GREAT randomized trial, table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC6593854/) · [GREAT economic evaluation](https://www.ncbi.nlm.nih.gov/books/NBK538640/)

VALID tested up to ten hours of community occupational therapy with the person and family carer versus usual UK services in 468 pairs. At 26 weeks the adjusted Bristol Activities of Daily Living Scale difference was 0.35 points (95% CI −0.81 to 1.51). From the health and personal social services perspective, the added six-month cost averaged **£784** (95% CI £233–£1,334, 2016–17 prices) and the estimated QALY gain was 0.00664 (−0.00404 to 0.01732). Valuing one QALY at £20,000 supports about **£133** in added total cost at that effect estimate. Closing the gap would require about **£651 less cost per participant** at unchanged effectiveness. The published joint analysis gave a net monetary benefit of −£651 (95% CI −£878 to −£424). These studies support measuring the chosen task directly and budgeting separately for broader independence. [VALID clinical trial](https://doi.org/10.1371/journal.pmed.1003433) · [VALID economic analysis, table 2](https://doi.org/10.1371/journal.pone.0262828)

The budget calculation uses the reported incremental QALYs multiplied by a stated value, less the incremental service costs. It uses the study currency and horizon. The monetary estimates apply to the service that measured costs. The ten-point offer threshold in the functional-outcome analysis is hypothetical. [Published costing inputs](service_inputs.csv) · [Cost scenarios](service_budget.csv)

## Reproduction

Use the shared ParticleGAN environment plus pandas, openpyxl and SciPy. The source SPSS reader also uses pyreadstat. The source command fetches the original file if the supplied path is absent. The target reader can download its workbook or accept a local file with `--source`. Both check file digests. Output comparisons run without replacing committed results. [Training environment](../risk_readout/README.md) · [ALZ formulation](../inputs/formulation.json)

```sh
root=research/replication_priorities
study="$root/rehabilitation_offers"
python3 -B "$study/development.py" "/tmp/ad_s1.sav"
for setting in primary challenger; do
  for seed in 22 251; do
    python3 -B "$root/participant_decisions/train_profiles.py" "$setting" "$seed" --data-dir "$study" --check-pypi || exit 1
  done
done
python3 -B "$study/forecast.py"
python3 -B "$study/target.py"
python3 -B "$study/evaluate.py"
python3 -B "$study/interaction.py"
python3 -B "$study/budget.py"
```
