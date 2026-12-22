# Did the diabetes drug with fewer dementia reports protect thinking?

**We found no clear benefit on thinking when we checked the model’s pick against direct testing.** We used ParticleGAN and Google’s CellGemma to choose between diabetes medicines. We then checked the choice against trial records. This retrospective analysis cannot guide an individual treatment change.

Our model favored **linagliptin over glimepiride**. In [CAROLINA](https://clinicaltrials.gov/study/NCT01243424?tab=results), we counted serious reports under three names. The possible overlap gives a range of people.

| What was measured | Linagliptin | Glimepiride |
| --- | ---: | ---: |
| Alzheimer’s dementia report | 1 of 3,023 | 2 of 3,010 |
| Any named dementia report | 13–16 of 3,023 | 19–22 of 3,010 |
| Accelerated decline on thinking tests | 449 of 1,618 | 426 of 1,545 |

**Direct testing matters more here.** The [cognition study within CAROLINA](https://pmc.ncbi.nlm.nih.gov/articles/PMC8099814/) followed a subset for a median 6.1 years. Accelerated decline occurred in **27.8% versus 27.6%** (odds ratio 1.01, 95% interval 0.86–1.18). The tests and the reports used different definitions and denominators. For the broader dementia reports, the range of 95% odds intervals was 0.27 to 1.72. Neither measure establishes an effect on everyday independence or on people living with Alzheimer’s.

In [GRADE](https://pmc.ncbi.nlm.nih.gov/articles/PMC12090067/), our model picked sitagliptin over glimepiride. At four years the adjusted delayed recall score was 9.2 in each group. The test across all four treatments gave P = 0.59. The serious event table did not supply a dementia comparison there. Our [original dapagliflozin versus sitagliptin question](DIABETES_CHOICE.md) also remains open.

**What would we study?** Prioritize trials that measured memory and everyday skills over time in people at risk. Keep [candesartan versus lisinopril](MEMORY_PRESSURE.md) separate from this diabetes comparison. A faster timed test alone cannot establish lasting independence.

## What did our broader search recover?

We kept the [original 11 trials](DIABETES_CHOICE.md), then added 19 that compared diabetes medicines directly. We checked all 30 for serious reports under the original name and under related names.

| Search | First 11 with counts | Added 19 with counts | Total | Trials with a lower rate on one drug | Pairs we could score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original name | 1 of 11 | 1 of 19 | 2 of 30 | 1 | 1 |
| Broader definition | 1 of 11 | 1 of 19 | 2 of 30 | 1 | 1 |

Of 6,851 participants in two trials with counts, 3 had a serious report naming Alzheimer’s dementia and 32 to 38 had a serious dementia report of any type. The second trial listed zero in both groups. Broadening the diagnosis changed the question and gave us no additional trial. We left missing counts blank. Two terms can refer to one person. In each arm we took the largest listed count as the minimum and the sum, capped at group size, as the maximum. The range covers only the reports we found. People whose event was never listed could change the result.

**No direct trial ruled out equal odds.** To score a pair, one medicine had to have a lower reported proportion under every possible overlap in at least one trial, with no other trial giving the opposite result. We kept a pair with conflicting results out of the score. We counted a pair once even if several trials tested it.

![Of 18 drug pairs, only one had a difference in serious dementia reports we could score. Changing one case left its direction unchanged. Measured thinking showed no clear benefit.](../../../docs/matched-reports.svg)

## Did ParticleGAN help us choose?

**We found no reliable advantage.** Using the broader definition, our model picked the drug with a lower reported rate in 1 of 1 trial and 1 of 1 pair. The only usable comparison came from the additional trials. Removing that pair left no test. Drug order was a convention, with no clinical meaning. A rule that always takes one side can look good in a very small test.

| How we chose | Pairs that matched the lower reported rate |
| --- | ---: |
| ParticleGAN 0.19.1 Unified v17 + CellGemma | 1 of 1 |
| Measured tissue + CellGemma | 0 of 1 |
| Compressed tissue + CellGemma | 0 of 1 |
| Unified v21 profile + CellGemma | 1 of 1 |
| Always the first drug listed | 1 of 1 |
| Always the second drug listed | 0 of 1 |

**How easy was it to change a result?** After seeing the counts, we tried adding or removing a single affected person in one trial arm, keeping its size fixed. We tried each possible arm in turn. The same drug kept the lead in 1 of 1 trial and 1 of 1 pair. Four changes in one group could erase the reported advantage in CAROLINA. With only one comparison and a much better direct measure of thinking, we give the report count little weight. This tests sensitivity to one record. It cannot correct incomplete reporting.

## Can a common placebo connect more trials?

We compared each drug with its own placebo for the original Alzheimer’s dementia term. These trials enrolled people with type 2 diabetes and established cardiovascular disease. They followed people for about three years on average or at the median, with different safety reporting windows.

| Trial and medicine | Active | Placebo | Odds ratio (95% interval) |
| --- | ---: | ---: | ---: |
| [TECOS](https://pubmed.ncbi.nlm.nih.gov/26052984/) · sitagliptin | 2 of 7,266 | 1 of 7,274 | 2.00 (0.10–118.16) |
| [EMPA-REG](https://pubmed.ncbi.nlm.nih.gov/26378978/) · empagliflozin | 1 of 4,687 | 0 of 2,333 | No finite estimate |
| [VERTIS CV](https://pubmed.ncbi.nlm.nih.gov/32966714/) · ertugliflozin | 2 of 5,493 | 0 of 2,745 | No finite estimate |

We estimated how each of the last two drugs compared with sitagliptin **through placebo**. A ratio below one favors the other drug. The estimates and 95% intervals were unbounded above for each comparison. The lower limits were 0.004 for empagliflozin and 0.009 for ertugliflozin. There were only six people with a report across all three trials.

These [indirect comparisons](https://training.cochrane.org/handbook/current/chapter-11) share TECOS. Removing either study in a comparison removes that estimate. Risk, other treatments and opportunities to observe an event can differ across trials. The registry windows extend up to 68 months in TECOS, five years in EMPA-REG and about six years in VERTIS CV. None of the six tests across the three projects passed the joint adjustment.

<details>
<summary>How we predicted, counted and checked the results</summary>

We published [the rules](https://github.com/difflabai/alz-perturb-gan/blob/898e255ea174b4dfc77ca1fbe4c892a217b7dffd/research/treatment/current_v17/MATCHED_REPORTS_PLAN.md) and [the scores](https://github.com/difflabai/alz-perturb-gan/blob/5c6e93aa5d5fbf22dee286c1ebbbd115e2d029ff/research/treatment/current_v17/matched_reports/scores.csv) before merging the additional counts into this comparison. Earlier trial results were already known. We kept all eight earlier scores, added five medicines with comparable 1 µM inputs and ran each new CellGemma question twice. This is a modeled input concentration. It says nothing about a clinical dose. We used the same [balanced ranking and measured controls](FORMULATION_CHECK.md) as before. A repeated prediction adds no patient.

For the primary analysis, we calculated exact conditional 95% odds intervals at both extreme overlaps. We used a fixed-margin conditional comparison of the two active versus placebo odds ratios and adjusted the six two-sided tests together by Holm’s method. We required the model to beat the controls, keep its advantage with each pair left out and identify at least two independent, clear results for a pair with relevant patient evidence. None did. We added the [one-case check](https://github.com/difflabai/alz-perturb-gan/blob/638abca5cff6e4b81f410bc4cb9a3a5d8c1bbfc8/research/treatment/current_v17/matched_reports_stress.py) after [saving the main results](https://github.com/difflabai/alz-perturb-gan/blob/eba4516542f123403df7e1ddf9baf0e389c90567/research/treatment/current_v17/matched_reports/evaluation.json).

* [Trials, arm IDs, dates, blinding and reporting windows](matched_reports/protocols.csv) · [Terms and denominators](matched_reports/terms.csv) · [Other serious events and deaths](matched_reports/controls.csv)
* [Scores](matched_reports/scores.csv) · [Every trial](matched_reports/trial_errors.csv) · [Every pair](matched_reports/pairs.csv) · [Coverage](matched_reports/recovery.csv) · [Controls and chance](matched_reports/accuracy.csv) · [Remove a pair](matched_reports/omissions.csv)
* [Change one report](matched_reports/stress_trials.csv) · [Effect on drug pairs](matched_reports/stress_pairs.csv) · [Model after changes](matched_reports/stress_summary.csv)
* [Within each placebo trial](matched_reports/within.csv) · [Indirect estimates and adjusted tests](matched_reports/bridge.csv)

Use the [project environment](RELEASE.md) in this directory to check the saved model outputs and counts, then repeat the analysis.

```sh
export PYTHONPATH=..:../trial_effects
python matched_reports_infer.py --check
python matched_reports_counts.py --check
python matched_reports_eval.py --check
python matched_reports_stress.py --check
python -m unittest test_matched_reports test_matched_reports_stress
```

For a new inference check, pass the model snapshot and the release wheel to [the inference script](matched_reports_infer.py). Use `--prepare --check` for the prompts, then `--check` for inference. For raw extraction use [the counts script](matched_reports_counts.py) with `--archive` and `--active` pointing to the [earlier archives](METABOLIC.md) and [direct trial snapshot](DIABETES_CHOICE.md). Check hashes before interpreting an updated registry.

</details>
