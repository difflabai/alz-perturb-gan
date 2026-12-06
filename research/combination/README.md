# Does adding memantine to continued donepezil preserve community living?

In DOMINO-AD, 295 community-dwelling people with moderate-to-severe Alzheimer’s had already been taking donepezil. The 52-week assignments crossed continuing or tapering off donepezil with starting memantine or its placebo. This analysis counts a permanent nursing-home placement or death before placement as a documented loss of community living. It keeps withdrawals separate. Community residence does not measure the ability to live without assistance. [Trial flow, figure 1](https://www.centre-alzheimer-jeunes.fr/wp-content/uploads/2018/07/Howard-LancetNeurol2015.pdf#page=5) · [Trial report](https://pubmed.ncbi.nlm.nih.gov/26515660/)

## Randomized outcomes

| Assignment | People | documented in community | withdrawn before an event | death before placement | permanent placement | Primary event |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Withdraw donepezil | 73 | 34 | 6 | 9 | 24 | 33 (45.2%) |
| Continue donepezil | 73 | 42 | 5 | 13 | 13 | 26 (35.6%) |
| Withdraw and start memantine | 76 | 32 | 15 | 7 | 22 | 29 (38.2%) |
| Continue and add memantine | 73 | 45 | 8 | 7 | 13 | 20 (27.4%) |

Adding the second agent to continued donepezil changed the documented primary event rate by **−8.2 (95% CI −22.7 to +6.8) per 100**. The combination-minus-neither difference was −17.8 (95% CI −32.3 to −2.2) per 100. The additive interaction was −1.2 (95% CI −22.5 to +20.2) per 100. It measures how much the observed combination effect differed from the sum of the two individual effects. The cited intervals are pointwise. [All randomized comparisons and simultaneous bounds](contrasts.csv)

The add-on groups and donepezil-alone groups each had 13 placements. The difference in the composite count came from deaths before placement (7 versus 13). If all unobserved outcomes after withdrawal can vary, the sample bounds for the combination-minus-donepezil difference are −15.1 to +2.7 events per 100. These bounds omit sampling uncertainty. Looking across memantine assignments, 26/146 assigned to continue donepezil and 46/149 assigned to withdraw it were placed in year one. The trial’s post-hoc time-to-placement analysis estimated a withdrawal hazard ratio of 2.09 (95% CI 1.29 to 3.39). Death was censored in that analysis. This supports taking the near-term risk of stopping established donepezil seriously. The extra benefit of adding memantine for remaining in community accommodation is uncertain. [First-year randomized contrasts](contrasts.csv) · [Authors’ time-to-event analysis](https://pubmed.ncbi.nlm.nih.gov/26515660/)

After year one, participants and clinicians chose treatment. Over four years there were 42, 36, 41 and 43 documented placements in table order. In the two continued-donepezil groups, 11/73 on donepezil alone and 4/73 initially assigned the combination were still under observation without placement at the end of follow-up. Withdrawals and deaths before placement prevent interpreting the complement of placement as survival in the community. [Annual risk sets, competing events and withdrawal bounds](followup.csv)

An independent 24-week trial enrolled 404 people already taking donepezil. Daily function on ADCS-ADL19 declined by an average of 2.0 points with add-on memantine and 3.4 with add-on placebo. That study addresses short-term ability to perform daily activities. In AD2000, a different group with mild-to-moderate disease randomized to donepezil or placebo had estimated three-year institutionalization risks of 42% and 44%. Neither trial independently establishes a residential-placement benefit from combining the two drugs. [Independent add-on trial](https://pubmed.ncbi.nlm.nih.gov/14734594/) · [AD2000](https://pubmed.ncbi.nlm.nih.gov/15220031/)

## Predicting the held-out combination

We trained on the group receiving neither treatment and the two groups receiving one treatment. Each treatment arm had two seeds and two transport settings, using the ALZ Unified v17 formulation on ParticleGAN 0.16.2 for 3,000 updates. Each fitted model generated 4,096 draws. Both the empirical and model-based predictions used the same source arms. An additive rule sums the probability changes for each category. A multiplicative rule sums changes in category log odds. Both impose a specified interaction assumption. The held-out combination supplies the only test arm. [Protocol and amendments](PROTOCOL.md) · [Training receipts](fits)

| Source | Rule | Event forecast | Error (percentage points) | Log loss |
| --- | --- | ---: | ---: | ---: |
| Observed | additive | 29.13% | 1.73 | 1.1140 |
| Observed | multiplicative odds | 30.25% | 2.86 | 1.1016 |
| Observed | neither | 45.33% | 17.94 | 1.1441 |
| Observed | first alone | 36.00% | 8.60 | 1.1063 |
| Observed | second alone | 38.46% | 11.06 | 1.1627 |
| Observed | mean of single agents | 37.23% | 9.83 | 1.1046 |
| ParticleGAN | additive | 30.56% | 3.16 | 1.1205 |
| ParticleGAN | multiplicative odds | 31.40% | 4.00 | 1.1147 |

The closest empirical forecast used **additive** (error 1.73 percentage points). The closest model forecast used additive (error 3.16). No model rule beat every empirical rule on both primary-risk error and full-distribution log loss. Comparing the lowest-log-loss model and empirical forecasts, the mean paired loss difference was +0.0131 (conditional approximate 95% CI +0.0003 to +0.0258, lower favors the model). The interval covers held-out outcome sampling only, and the pair was selected by its observed score. [All predictions](scores.csv) · [Paired loss differences](loss_differences.csv)

The estimated benefit of adding the second agent was +8.2 events prevented per 100 (95% CI −6.8 to +22.7). The decision analysis shows which rules would choose the combination if it had to prevent more than 0, 1, 2 or 5 events per 100. The thresholds illustrate how the decision changes with the value placed on an extra treatment. [Threshold-specific choices and observed shortfall](thresholds.csv)

Using the same additive rule, observed arm frequencies missed the held-out event rate by 1.73 percentage points and ParticleGAN missed by 3.16. The additive model predicted 5.1 fewer placements or deaths per 100 when memantine was added. The directly randomized interval ranged from 6.8 more to 22.7 fewer, so the trial leaves a five-event benefit unresolved. [Model draws](draws.csv) · [Decision thresholds](thresholds.csv)

## Reproduce

Use the [shared study environment](../clinical_response_replication/README.md) and run from the repository root.

```sh
python -B research/verify_formulation.py --check-pypi
python -B research/combination/forecast.py
python -B research/combination/score.py
python -B research/combination/thresholds.py
python -B research/combination/followup.py

# Retrain the neither-treatment arm for one setting and seed in a separate checkout.
python -B research/combination/regimen.py neither primary 22
```
