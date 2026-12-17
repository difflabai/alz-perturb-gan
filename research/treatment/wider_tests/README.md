# Which neuron signals repeated?

**With five choices, the first lab reading found three repeat signals.** Chemistry found one. The model using ParticleGAN and CellGemma found none. We don’t have a new treatment for memory loss.

![The first lab reading found three repeat signals in five choices, chemistry found one and the combined model found none.](../../../docs/wider-tests.svg)

The lab measured the ratio of phosphorylated tau to total tau and the cells’ energy supply, using ATP. We wanted the ratio to fall without a large drop in ATP. Each of the two early readings had to meet both limits. These were repeated lab measurements in human neurons. The study did not measure memory or everyday independence.

## Which of the first five held up?

We picked the five compounds that cleared both limits by the widest margin on the first reading. We then checked the second reading and a [later pair of tests](../../../paper_watch/drug_screen/results/confirmation_subset.csv) separately.

| Compound | Second reading | Later pair | What limits the result |
|---|---|---|---|
| Berberine | Passed | Passed | A [separate human neuron screen](../../../paper_watch/drug_screen/results/neurite_overlap.csv) flagged cell damage at both 0.5 and 5 µM. |
| Lovastatin | Passed | Unknown | The lab used about 4,000 times our [estimated free blood peak](../cell_checks/README.md). |
| Atorvastatin | Passed | Passed | The lab used about 3,800 times the estimate. A [trial in 640 people](https://pubmed.ncbi.nlm.nih.gov/20200346/) found no significant clinical benefit for mild to moderate Alzheimer’s. |
| Perphenazine | Fell short | Fell short | No repeat signal. |
| Sulconazole nitrate | Fell short | Unknown | No repeat signal. |

The chemistry model picked up suloctidil. Its two early readings passed. We have no later result for it. The combined model’s first five had four missing later results and one known miss. We cannot call the four missing tests failures.

## Where the shortcut breaks down

**Testing only the 43 compounds that passed the first time saves 1,043 second readings.** It keeps all seven that passed twice by definition. But 19 other compounds passed the second reading alone. And among the 55 compounds with later tests, **20 passed the later pair and only six of those passed the original first reading**. Treating the first reading as final would have skipped 14. The original researchers selected the later group partly using their tau results. We cannot use that rate to fill in the other 1,031.

| How we picked five | Passed twice | Passed twice with order reversed | Low ATP on either reading, original order |
|---|---:|---:|---:|
| First tau and ATP readings | 3 | 4 | 0 |
| Regression using those readings | 3 | 5 | 1 |
| First tau reading alone | 1 | 0 | 4 |
| Chemistry | 1 | 1 | 2 |
| Combination with ParticleGAN | 0 | 0 | 1 |
| Combination with measured cells | 0 | 0 | 1 |
| First reading plus the ParticleGAN combination | 0 | 0 | 1 |

The first two rules require an initial lab test for every compound. The regression also uses results from unrelated training compounds. Reversing the order uses the same measurements. That five out of five is a sensitivity check. A separate test would need an unselected group with new readings and a measure of nerve cell function.

## How much data did we keep?

* Of **1,516** compounds with two tau and ATP readings, 13 passed. We matched **1,086** to 24-hour gene profiles within a factor of two of the 5 µM test level. This left seven signals in six chemical families. Only ten compounds had the exact level and none of them passed.
* Three of **136** verified product matches passed twice. These were lovastatin, atorvastatin and simvastatin. All three were tested above the blood estimates. Of 12 with a lab level within the lower estimate, zero passed. Blood levels do not establish brain exposure. A [simvastatin trial](https://pubmed.ncbi.nlm.nih.gov/21795660/) also found no slowing of symptoms in mild to moderate Alzheimer’s.
* The two combined models each got zero in ten. Over the whole ranking the ParticleGAN combination scored below chemistry on average precision. The difference was −0.055, with a 95% range of −0.373 to −0.001 across [chemical family resamples](intervals.csv). The two model combinations were too close to distinguish. A new run with the same measurements cannot tell us whether a drug protects memory.

[First-reading design](FIRST.md) · [All five and ten comparisons](first.csv) · [Costs and misses](first_cost.csv) · [Names](first_slots.csv) · [All 80 later results in the original study](../../../paper_watch/drug_screen/results/confirmation_subset.csv)

## How we compared rankings

We used existing results. The new [plan](https://github.com/difflabai/alz-perturb-gan/commit/d396a052ea5249be17861c9c956294f07e705aca), [input data](https://github.com/difflabai/alz-perturb-gan/commit/40fdbfd3eb73204fabd9c9cfba6e545e979c2e1d) and [predictions](https://github.com/difflabai/alz-perturb-gan/commit/0615a5679ed43615078eeeca47186d1e3937deb4) were recorded in separate commits. Each method had five picks from the same 1086 compounds in the main comparison. No test compound or close chemical relative could contribute training results to its own prediction.

We combined a [tissue score](../drug_readouts/PLAN.md) with a model that used chemical similarity and Google CellGemma. We compared generated cell profiles from [ParticleGAN 0.18.1](../current_v17/RELEASE.md) with measured profiles, drug text alone in the same model, and simple alternatives. Each model saw the same list of eligible test drugs. The check with a narrower concentration range removes distant cell lines before computing each average. It cannot establish the drug concentration in a person’s tissue.

[Original neuron data and study design](../../../paper_watch/drug_screen/PROTOCOL.md) · [Picks and results](slots.csv) · [All outcomes](outcomes.csv) · [Rankings and coverage](results.csv) · [How to reproduce](REPLAY.md)
