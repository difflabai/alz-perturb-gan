# Does fitting the treatment arms separately improve a forecast of dementia progression?

In TRAILBLAZER-ALZ 2, the separate-arm model predicted 10.4 fewer confirmed stage progressions per 100 people with mild dementia on donanemab. The trial observed 9.7 fewer per 100 (95% CI 3.0–16.3). The close treatment difference concealed a substantial error in each group. The model predicted progression in 27.1% on donanemab and 37.5% on placebo, compared with 17.5% and 27.2% observed. Development used participants with mild cognitive impairment from the same randomized trial. The two groups contained different participants. [Trial analysis, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC13178146/#T2) · [Stage and need for home support](../daily_function/README.md)

| Outcome and evaluation group | Observed active minus placebo, pp | Shared weights | Separate weights | Source arm frequencies | Frequencies shrunk halfway to pooled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Donanemab, confirmed stage worsening in mild dementia | −9.7 | 0.0 | −10.4 | −12.1 | −6.0 |
| Donepezil, global improvement in phase IV Lewy body dementia | +13.0 | +19.9 | +33.2 | +31.0 | +15.5 |

The second comparison trained on the Japanese phase II 10 mg and placebo groups and tested in a separate phase IV trial of a strategy that titrated toward 10 mg. Its primary seven-category comparison had P=0.408. The binary improvement difference had a 95% interval of −2.5 to +27.7 points. The separate model overpredicted that difference by 20.2 points. Shrinking both source risks halfway toward their pooled rate brought the error to 2.5 points. The trials enrolled people with Lewy body dementia and studied donepezil. They provide no direct estimate for donanemab in mixed pathology. [Phase II study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3504981/) · [Phase IV study](https://doi.org/10.1111/psyg.13091) · [Measured daily-activity and safety outcomes](../setting_evidence/README.md)

The donanemab comparison supports slower progression in the studied population. These forecasts lack sufficient accuracy to estimate an individual’s risk of progression or need for care.

## Reproducing the forecasts

The comparison reuses the four published shared fits per outcome and adds eight separate-arm fits per outcome. Both approaches use the same ALZ Unified v17 architecture, ParticleGAN 0.16.2, two transport settings and seeds 22 and 251. The separate approach fits one model per randomized arm on the development counts alone. At 1,500 updates per arm it matches the shared model’s total of 3,000 updates. Continuing to 3,000 per arm doubled the total updates and gave the same primary positive-draw forecasts at the reported precision. The tables use the average of the two primary seed forecasts. Continuous predictions, the challenger, arm-level errors and simple baselines are available in the score files. These are retrospective checks on published outcomes. [Protocol](PROTOCOL.md) · [ALZ configuration](../inputs/formulation.json) · [Development counts](development.csv) · [Forecasts](forecasts.csv) · [Scores](scores.csv)

From the repository root, check the saved results offline with the first command. Use the pinned training dependencies to repeat the fits and verify the current PyPI wheel. [Dependencies](../risk_readout/requirements.txt)

```sh
python3 research/replication_priorities/arm_sharing/evaluate.py
python3 research/replication_priorities/arm_sharing/train_arms.py stage --check-pypi
python3 research/replication_priorities/arm_sharing/train_arms.py global_improvement --check-pypi
```
