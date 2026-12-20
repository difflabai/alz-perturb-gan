# Did the tau signals survive a check for misleading readings?

**Nine of 20 did. None of those nine gave us a new medicine to pursue for memory.** Separately, nifedipine stood out in a review of registered drugs. All six submissions passed the linked tau readouts. The amount used in human neurons exceeded a reported blood peak, and the cell-energy checks disagreed.

![ParticleGAN picked nine clear passes, nine unclear results and two misses. A simple model of the first reading picked 11 passes.](../../../docs/matched-retests.svg)

## Why 20 signals became nine

Each ParticleGAN choice changed the [second tau reading](https://pubchem.ncbi.nlm.nih.gov/bioassay/1460). Two failed the [interference check](https://pubchem.ncbi.nlm.nih.gov/bioassay/1463) and nine had unclear results. Eight of the nine were flagged as possible quenchers, meaning a compound may dim the light used to measure tau. We left them unresolved. The true number of passes could be between **9 and 18**.

The [first reading](https://pubchem.ncbi.nlm.nih.gov/bioassay/1468) and the second measure different aspects of the [same tau fragment experiment](https://pubchem.ncbi.nlm.nih.gov/bioassay/1475). They do not count as independent repeats. The lab score found one clear pass. A model of the first test alone got **11** and six unclear. A random list would average 2.37 passes. ParticleGAN beat the lab score even if all seven of the lab score’s unknowns passed, but it did not beat that simple model. Scoring only the 645 clear outcomes would make ParticleGAN look stronger at 16 of 20. We cannot know in advance which measurements will be clear.

## What happened to the medicines?

We checked [all 30 registry or previous-list matches](recheck/medicines.csv). Twenty-one submissions linked to phase 4 records represented 12 parents. Eleven submissions passed, five fell short and five were unclear. None of the 15 matches eligible for ranking made the top five in their group. We checked the individual compounds regardless of their rank.

* **Nifedipine ranked 32nd.** In six submissions of the same structure, the second reading gave half-responses between 3.55 and 19.95 µM. These are not six independent experiments. At 5 µM, [human neurons](https://pmc.ncbi.nlm.nih.gov/articles/PMC6414424/) showed a lower phosphorylated tau ratio in all four readings. But energy scores in the first two were −4.73 and −2.15, both below our −1 cutoff. The [two later scores](first/confirmation.csv) were −0.21 and −0.20, both above it. We would need consistent cell health at a credible brain exposure.
* **Inamrinone** passed on one submission. The other submission was unclear, as was the [repeat on the passing submission](recheck/additional_calls.csv). The [neuron measurements](../wider_tests/outcomes.csv) under the name amrinone missed the tau threshold.
* **Daunorubicin** passed twice and its hydrochloride once. Doxorubicin hydrochloride also passed. For the exact daunorubicin parent, the lower neuron energy score was −2.47 at 5 µM. The salts are outside the single-component ranking. None of these results shows preserved memory or daily function.

**Exposure check for nifedipine.** A [single extended-release product](https://dailymed.nlm.nih.gov/dailymed/fda/fdaDrugXsl.cfm?setid=ca5b0178-4e5f-4077-ada5-7058b0a03858) reports an average fasting peak of 115 ng/mL after a 90 mg tablet. Dividing by its molecular weight of 346.3 gives **0.332 µM total**. At 92–98% binding the estimated free range at that peak is 0.0066–0.0266 µM. The nominal neuron level is about 15 times that total peak. Neither blood nor nominal culture concentration tells us the free amount in brain tissue. We would set it aside on this evidence.

## What did we recover?

Across 275,712 first-screen submissions, 1,071 were active inhibitors. Twenty-five lacked complete matching readouts. Of the remaining 1,046 submissions we excluded 53 multi-component entries and 21 other submissions of the same structure from ranking. Among **972** structures in 482 families, **115** passed, 530 missed and 327 were unclear. A separate [repeat experiment](https://pubchem.ncbi.nlm.nih.gov/bioassay/1559) covered 20 of the original submissions with all three [repeat calls](recheck/additional_calls.csv). Five failed and 15 were unresolved. Only two original passes had that check. Both were unresolved. No repeat covered our 20 picks.

## Did ParticleGAN improve the choice?

**We did not see a consistent advantage.** We withheld entire chemical families and selected five compounds in each of four groups. With a quarter, half and all of the training families, ParticleGAN got 5, 8 and 9 passes out of 20. The unresolved counts were 14, 12 and nine. At full training, ParticleGAN could have anywhere from eight fewer to seven more passes than logistic regression trained on first readings alone. One structure contained two symbols outside the vocabulary. Dropping that structure left the main count unchanged. After removing the largest family or excluding structures familiar to the earlier neuron models by connectivity and any unknown tokens, the count remained 9.

<details>
<summary>Compare the search, the individual tests and the controls</summary>

Each row gets 20 slots. Families counts distinct passing families. Overlap counts shared choices with ParticleGAN. Pair order is the share of comparisons where a known pass ranked above a known miss from a different family in the same group, with half credit for a tie. The last column gives the 95% interval for **ParticleGAN passes minus this rule’s passes**, keeping predictions fixed and drawing whole families again 10,000 times within group. A zero in the interval means we cannot distinguish the results here. These intervals do not account for trying many rules.

| How we chose | Pass | Unclear | Families | Overlap | Pair order | Difference |
|---|---:|---:|---:|---:|---:|---:|
| **ParticleGAN** | 9 | 9 | 9 | 20 | 89.7% | — |
| First lab score | 1 | 7 | 1 | 0 | 41.6% | 1 to 13 |
| Logistic, first results only | 11 | 6 | 9 | 0 | 74.0% | -8 to 7 |
| Logistic, all inputs | 10 | 10 | 9 | 7 | 93.8% | -6 to 5 |
| Ridge, all inputs | 10 | 10 | 10 | 7 | 92.6% | -6 to 6 |
| Random forest | 10 | 9 | 8 | 9 | 93.9% | -7 to 4 |
| Best starting rule | 8 | 10 | 8 | 16 | 87.1% | -2 to 3 |
| Fresh random proposals | 8 | 10 | 8 | 16 | 87.1% | -2 to 3 |
| Small random changes | 9 | 9 | 9 | 15 | 87.3% | -5 to 3 |
| Always use the generator | 11 | 9 | 9 | 12 | 89.4% | -6 to 3 |
| ParticleGAN, seed 22 | 8 | 10 | 8 | 16 | 87.1% | -2 to 3 |
| ParticleGAN, seed 251 | 9 | 9 | 9 | 20 | 88.6% | -1 to 2 |
| Omit first readings | 11 | 9 | 8 | 14 | 91.2% | -6 to 3 |
| Omit six other screens | 8 | 10 | 8 | 16 | 86.8% | -2 to 3 |
| Omit chemistry and both networks | 5 | 10 | 5 | 1 | 52.7% | -2 to 10 |
| Omit both networks | 9 | 11 | 7 | 14 | 89.7% | -5 to 4 |
| Use published tokenizer | 11 | 9 | 10 | 13 | 90.2% | -7 to 2 |
| Optimize pairs only | 11 | 9 | 9 | 15 | 90.2% | -5 to 2 |
| Availability alone | 4 | 6 | 4 | 1 | 63.7% | -1 to 11 |
| Shuffled labels | 2 | 6 | 2 | 1 | 49.8% | 1 to 12 |

[ParticleGAN 0.19.0](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.19.0) proposed weights for 16 inputs. We used the best 24 of 64 starting rules as examples, trained Unified v21 for 1,200 updates and tested 24 new proposals per seed on training groups. The best starter stayed if no proposal scored higher. We averaged the two chosen sets of weights. On the full comparison, a proposal beat the starter in **2 of eight** training runs. The 24 proposals produced an average of **21.0 distinct lists** per run in the held group. We completed 88 generator fits including training sizes and controls. Repeated fitting adds no independent observations.

The search used the initial assay, chemical similarity, [ChemBERTa](RECHECK_PLAN.md), three frozen neuron models as one representation and six other lab screens. The two learned representations model chemical structure. We did not run CellGemma on these submissions. The published tokenizer gave identical inputs for different compounds on 6 rows. Reading whole chemical symbols removed those collisions. That correction did not give a reliable gain. The neuron training list included 14 exact parents and 20 matches by connectivity. These screens supply different outcomes. [Input coverage](recheck/network_coverage.csv) · [Token audit](recheck/tokens.csv) · [All 114 rankings and subsets](recheck/orders.csv.gz) · [Paired comparisons and unresolved bounds](recheck/tests.csv)

</details>

## Trace the result

This is retrospective work with [known examples](../original_screens/README.md). We held the response for an entire family out of fitting, including preprocessing. We used only the lowest eligible submission per full chemical key, then rechecked every registered form separately. A compound can have several submissions. A different sample never fills a missing measurement in this analysis. The selected follow-up subset does not provide a pass rate for the original library.

[Plan](RECHECK_PLAN.md) · [Initial measurement audit](RECHECK_READINGS.md) · [Training decision](RECHECK_FIT_PLAN.md) · [Scores locked before grading](https://github.com/difflabai/alz-perturb-gan/commit/f2787947dbdb683b9583559b58b0a015f0a0dbed) · [All submitted samples and calls](recheck/results.csv.gz) · [All choices](recheck/chosen.csv.gz) · [Extra chemical matches](recheck/additional.csv) · [Replay](RECHECK_REPLAY.md)
