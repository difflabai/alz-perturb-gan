# Can other cells warn us about a misleading tau result?

**Six of eight compounds with warnings in both lab screens and a separate survival reading also looked encouraging on tau alone.** In the separate experiment all eight had survival below half the control value. They represent three families. Treat this as a reason to measure cell survival directly.

![In 20 picks ParticleGAN found 11 low energy warnings in neurons. A cell count at 10 µM found 12. Neither result measures memory.](../../../docs/three-checks.svg)

## What changes for the drug search?

**Albendazole shows why the extra check matters.** Both tau scores were low (−4.81 and −3.68). A later tau and energy check passed. Yet one original energy reading was low (−1.64), bone activity fell by 73% and 66%, and neuron survival in a separate experiment was 47% of control at 2 µM. These assays used different cells, amounts and timing. Require direct counts, preserved function and credible brain exposure before pursuing that signal. Antimycin A was the only compound in this group of 774 that passed both first tau and energy checks and it repeated on follow-up. We have no separate survival value for it here. That leaves the [original decision](FIRST.md) unchanged.

## Where the three screens agree

We matched the same **774 chemical structures** across three screens. Matching does not guarantee identical salts, exposure or uptake. Warnings were fixed [before comparing the models](THREE_PLAN.md). An alert means a low lab reading for that compound in that assay. It cannot establish harm or benefit in patients.

| What triggered an alert | Any alert in this tissue | Only in this tissue | Also in at least one other |
|---|---:|---:|---:|
| Airway growth below −1.96 in either donor, 5 µM | 30 | 24 | 6 |
| Bone cell ATP inhibition above 30% in any well, 2.5 µM | 17 | 4 | 13 |
| Neuron ATP below −1 in either repeat, 5 µM | 86 | 69 | 17 |

In all, 114 compounds had a warning. Only two had all three. ATP is a marker of cell energy. In the original tests, 24 of the 30 airway warnings appeared in both donors. Only 21 of the 86 neuron warnings appeared on both measurements from the same donor. Four bone warnings had readings on both sides of the cutoff. Only 352 of 774 compounds had multiple bone readings. See the [overlaps](three/overlap.csv) and [individual values](three/observations.csv.gz).

**A separate survival check.** We could match 529 compounds to [another neuron experiment at 2 µM](https://pubmed.ncbi.nlm.nih.gov/29166618/). The original rule flags survival below 90% of control. After seeing the data we also looked at very low readings, below half of control. We cannot tell whether adding the neuron warning improves on the bone warning alone because no bone-only case had this separate measurement.

| Earlier warnings | With a survival test / all | Below 90% | Below 50% |
|---|---:|---:|---:|
| Bone and neuron | 8 / 13 | 8 | 8 |
| Bone alone of these two | 0 / 4 | — | — |
| Neuron alone of these two | 45 / 73 | 26 | 1 |
| Neither bone nor neuron | 476 / 684 | 297 | 1 |

Five of those eight come from one family. Another two belong together. Six of eight had both tau scores below −2. The compounds in that table were observed in one donor in the [separate assay](https://github.com/difflabai/alz-perturb-gan/blob/c58765002dbaa3d74895475fc6099e3128ec64ee/research/treatment/current_v17/AMYLOID.md). We need an independent check in unrelated compounds before using this pattern to exclude anything.

## Did the combined model help?

**No clear advantage.** We asked each rule to choose five compounds from each of four groups, keeping entire chemical families out of fitting. The goal here was finding warnings, so a higher number means the rule found more potential problems. The neuron energy reading fell in either test at 5 µM. With 20 picks a random list would find 2.23 on average. ParticleGAN found **11**. It needed at least two extra warnings and a gain that held up to resampling against every [required alternative](THREE_FIT_PLAN.md).

| How we chose 20 | Found | Only here | Families found | Extra found by ParticleGAN, 95% range |
|---|---:|---:|---:|---:|
| Two other tests, regression | 8 | 0 | 6 | -2 to 7 |
| All inputs, regression | 5 | 3 | 5 | 0 to 10 |
| Starting rule | 12 | 7 | 10 | -2 to 3 |
| **ParticleGAN** | 11 | 6 | 9 | — |
| Optimize pairs instead | 6 | 4 | 5 | 0 to 8 |
| Without the two other tests | 12 | 7 | 10 | -2 to 3 |
| Without CellGemma | 10 | 5 | 8 | -1 to 5 |
| Without generated cell states | 12 | 7 | 10 | -2 to 3 |
| Without images, RNA and counts | 4 | 1 | 4 | 1 to 12 |
| Other tests only | 7 | 1 | 6 | -2 to 9 |
| CellGemma only | 2 | 2 | 2 | 3 to 14 |
| Shuffle training outcomes | 4 | 1 | 4 | 2 to 11 |
| New random proposals | 12 | 7 | 10 | -2 to 3 |
| Small changes to good rules | 7 | 3 | 5 | 0 to 8 |
| Cell count at 3.33 µM | 10 | 5 | 8 | -2 to 5 |
| Cell count at 10 µM | 12 | 7 | 10 | -2 to 3 |

Ranges use 10,000 resamples of families inside each group with the predictions held fixed. They describe variation in this panel, excluding uncertainty from fitting. Negative differences favor the comparison. The two count rows are separate comparisons. Each uses a different concentration in an unrelated cell line (A549). The 3.33 µM and 10 µM inputs each cover 311 compounds. Their 20 picks all had measurements. RNA covered 708 and images covered 516. Missing inputs got a neutral rank. The [full results](three/results.csv.gz) include availability alone and ties at the last slot. The count rules had ties at the cutoff in three and two groups, respectively. ParticleGAN had 2. All ties used the same structure key order.

## What we checked in the models

* **What was new.** We expanded the earlier three-screen match from 587 to 774. Of 345 families, one includes 204 structures. With that family removed we found 9 warnings in 20, with stricter identities 10 and in the earlier set 10. We rebuilt the lists from fixed scores for these [subsets](three/subsets.csv). All outcomes were already public. This is a retrospective development test.
* **Connected networks.** CellGemma received the same compound text with each tissue’s measured, compressed and ParticleGAN-generated inputs, plus a reference. We checked 12,400 inputs across the three projects, reusing 3,048 exact matches and computing 9,352 new ones. At 5 µM, all 774 drug prefixes and the blank [agreed](three/prefix.json) before the tissue information. Results from the target assay were kept out of that compound’s predictors. Its other two tissue measurements were available by design.
* **Search.** [ParticleGAN 0.19.0](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.19.0), Unified v21, learned from the best 24 of 64 starting rules with 16 inputs. For each of two seeds it proposed 24 new mixtures after 1,200 steps. We kept the starting rule if none improved on it. At full training, proposals won 2 of eight training comparisons. The two seeds separately found 12 and 8 warnings. The combined model found 7, 5 and 11 as we increased training families from a quarter to half to all. We completed 96 fits. Ordering across families was correct in 59.3% of eligible pairs. Rank correlation with the continuous reading oriented toward risk was 0.100.
* **Audit.** Inspect [predictions before grading](https://github.com/difflabai/alz-perturb-gan/blob/9b8c24c176d6ff8be96209d7e072745fec2bdfb0/research/treatment/current_v17/three/lock.json), [chosen compounds](three/picked.csv.gz), [training runs](three/training.csv), [weights](three/weights.csv), [comparisons](three/tests.csv) and the [decision](three/decision.json). The results for the other tissues use the same split. [Airway results](https://github.com/difflabai/copd-perturb-gan/blob/61d258a50ad9399e11a69737c188124dd20e1fef/research/treatment/current_v17/three/tests.csv) · [Bone results](https://github.com/difflabai/osteoporosis-perturb-gan/blob/b50bfea8e7dda6d129d663652431330166c0764b/research/treatment/current_v17/three/tests.csv).

<details><summary>Reproduce the results</summary>

Use these three repositories at their corresponding revisions. Set LUNG, BONE and NEURON to their absolute checkout paths. The linked revisions contain the code, fitted choices and raw numbers. Use the [model instructions](CONTEXT.md) for the CellGemma snapshot.

* [copd 61d258a5](https://github.com/difflabai/copd-perturb-gan/blob/61d258a50ad9399e11a69737c188124dd20e1fef/research/treatment/current_v17/three/lock.json)
* [osteo b50bfea8](https://github.com/difflabai/osteoporosis-perturb-gan/blob/b50bfea8e7dda6d129d663652431330166c0764b/research/treatment/current_v17/three/lock.json)
* [alz c5876500](https://github.com/difflabai/alz-perturb-gan/blob/c58765002dbaa3d74895475fc6099e3128ec64ee/research/treatment/current_v17/three/lock.json)

From research/treatment/current_v17 in each checkout, with the Python environment used for [the first readings](FIRST.md), run

```sh
export PYTHONPATH=..:../trial_effects
python three_base.py --check
python three_net.py "$GEMMA" --check
python three_read.py --validate --check
python three_fit.py --check
python three_eval.py --check
python three_chart.py --check
python -m unittest test_three test_three_fit test_three_chart
```

The default replay uses the saved vectors and proposals. To run model inference use three_net.py with the snapshot, --cache pointing to a private working directory and --check. Use --refit with three_fit.py to train proposals again. Inspect the [plan](THREE_PLAN.md) for the data sources and the outcome-free change to group allocation.

</details>
