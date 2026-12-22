# Did the diabetes drugs help memory or daily life?

[See our later direct comparison of two kinds of diabetes medicine](DIABETES_CHOICE.md)

**Neither dapagliflozin nor empagliflozin showed a clear advantage on a thinking test.** Our model put them third and ninth of nine. The measured tissue ranked them the same way. A short study for each drug leaves us unable to say whether either preserves independence. We would give these drugs **lower priority for Alzheimer’s treatment** than a candidate with evidence on everyday tasks. This comparison gives no reason to change diabetes care.

![Dapagliflozin had a 1.5 point advantage on a thinking test at 12 weeks and empagliflozin 0.2 at four weeks. Both 95% intervals also allow worse performance than placebo.](../../../docs/metabolic.svg)

## How did we get a more useful comparison?

Only five of our 71 follow-up trials reported the exact serious event called “Dementia Alzheimer’s type” for the selected groups. We looked for direct tests of thinking in people. We identified a **common 14-item test** called ADAS-Cog and recovered the results missing from one registry entry using a table in the trial paper. A lower score means fewer difficulties. We put every difference in the same direction so **a positive number below favors treatment**. Two separate trials cannot show which drug is better.

| Drug against placebo | What we could compare | Advantage in points (95% interval) |
| --- | --- | ---: |
| Dapagliflozin | 12 weeks, adjusted difference in change from the paper | +1.5 (−3.0 to +5.9) |
| Empagliflozin alone | 4 weeks, observed change in 12 vs 8 people | +0.2 (−4.0 to +4.4) |

**Dapagliflozin.** In [NCT03801642](https://clinicaltrials.gov/study/NCT03801642?tab=results) the [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12198475/) shows 48 randomized and two early withdrawals on treatment. The registry starts with 30 on drug and 16 on placebo. We found no clear difference on the primary brain chemistry measure (28 vs 15 with readings). The registry [lists the thinking tests without data](glucose_memory/availability.csv). We used the reported adjusted estimates in [Table 5](glucose_memory/dapagliflozin.csv). The sign of the listed raw placebo change on ADAS-Cog conflicts with the two means, 30.5 to 29.5. Exact test denominators were unclear. We didn’t reconstruct missing values from those means.

* Delayed story recall was **0.4 points worse** (1.6 worse to 0.9 better). A timed switching task also had an uncertain result.
* An attention test looked encouraging. We used the paper’s Stroop interference score, where a higher score is better. The registry lists word color. The estimated advantage was 4.2 points (0.1 to 8.4). The P value of 0.046 became 0.184 after adjusting for four additional tests. We kept that result separate from memory.
* Lean mass fell by **0.85 kg more** on dapagliflozin (0.19–1.50 kg more, Table 3). That matters when evaluating strength and daily independence. Neither group recorded a serious adverse event among the 46 who started.

**Empagliflozin.** [NCT05081219](https://clinicaltrials.gov/study/NCT05081219?tab=results) randomized 47 people to empagliflozin, intranasal insulin, both or double placebo. Of these, 42 finished and 40 contributed a thinking score. No serious event attributed to treatment was reported in the 46 assessed by week eight, the primary safety comparison. These numbers are too small to assess uncommon harms.

* Without insulin, the two groups worsened by about 1.0 vs 1.2 points at four weeks. **Two of ten placebo scores were missing.** Allowing the full range of possible changes for the two moves the advantage anywhere from −18.0 to +18.0 points. Using the smaller range from the component scores also allows both directions.
* With insulin, adding empagliflozin gave −2.5 points. Weighting each insulin condition equally gave −1.15 (−3.84 to +1.54). We estimated uncertainty from the group sizes and spread of changes. We can’t infer a meaningful interaction. The registry composite and the [paper’s modified score](https://pmc.ncbi.nlm.nih.gov/articles/PMC12504051/) are different. The paper found no clear benefit on daily activities from empagliflozin. A finding for intranasal insulin cannot be attributed to the oral drug.

[Questions fixed before this analysis](GLUCOSE_MEMORY_PLAN.md) · [Participants](glucose_memory/participants.csv) · [All six comparisons](glucose_memory/cognition.csv) · [Registry values](glucose_memory/registry.csv) · [Missing score bounds](glucose_memory/factorial.csv) · [Paper Table 4](glucose_memory/empagliflozin.csv)

## Did the one head-to-head signal tell us anything?

In [CAROLINA](https://clinicaltrials.gov/study/NCT01243424?tab=results) the model chose linagliptin over glimepiride. The measured input chose glimepiride. The serious Alzheimer’s code affected **1/3,023 vs 2/3,010**. But the [six-year cognitive study in that trial](https://pubmed.ncbi.nlm.nih.gov/33559704/) found accelerated decline in **449/1,618 vs 426/1,545**, odds ratio 1.01 (0.86–1.18). For that population of people with diabetes, the more direct comparison removes our reason to favor either choice for thinking.

This is also why we wouldn’t infer a treatment from a diabetes prevention study. In separate [trials of oral semaglutide](https://doi.org/10.1016/S0140-6736(26)00459-9) in people who already had early symptomatic Alzheimer’s disease, the drug did not significantly slow clinical decline. Semaglutide is a peptide, outside this nine-molecule comparison.

## Why check the concentration?

Both short trials studied 10 mg oral tablets. Our comparison used 1,000 nM in a model prompt. [Estimated free peaks](glucose_memory/exposure.csv) in blood are about 35 nM for [dapagliflozin](https://www.medicines.org.uk/emc/product/101218/smpc) and 36 nM for [empagliflozin](https://www.medicines.org.uk/emc/medicine/28973). The model input is **about 28 times higher**. Those peaks do not establish what reaches the brain. We’d check whether the predictions survive that change before trusting them on another trial.

[Dapagliflozin](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=ef9e9c8c-5460-4193-952a-0c249dd071bd) and [empagliflozin](https://www.dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=942a82a4-cbbd-4e44-9965-8d03f767912b) have warnings about fluid loss and ketoacidosis. A change in priority would require a longer controlled trial showing preservation of memory and day-to-day abilities, with follow-up after withdrawals and checks on weight, strength and serious harms.

## What did ParticleGAN add?

We ranked 15 drugs by how much their targets changed in tissue. Scores tied at the cutoff in all three diseases. For nine small molecules we could also ask Google’s [CellGemma](SECOND_GENE_PLAN.md) about the drug itself. We compared predicted gene changes with the changes we wanted to reverse. The main model used tissue profiles from [ParticleGAN 0.19.1](RELEASE.md), trained with the same two-group setup across the three projects. The comparison used the original measurements in the same calculation. Both read the first two positions in the model response. We kept both directions of change.

| First three of nine | First | Second | Third |
| --- | --- | --- | --- |
| ParticleGAN and CellGemma | Alogliptin | Sotagliflozin | Dapagliflozin |
| Measured tissue and CellGemma | Alogliptin | Sotagliflozin | Dapagliflozin |

Across all 15 drugs none met our initial screening rule, six fell short and nine had too little evidence. One of the model’s picks fell short and two were unresolved. The [first choices](https://github.com/difflabai/alz-perturb-gan/blob/f515e5b1ae680a7f1d0a61c56c1e81b02ee046d2/research/treatment/current_v17/metabolic/orders.csv) and [additional choices](https://github.com/difflabai/alz-perturb-gan/blob/f0604a1e38520f21ff0e32935134db9da3f4bac4/research/treatment/current_v17/additional/choices.csv) were public before we collected the corresponding counts for this analysis. We already knew study labels and some published results. Prior model training could include public reports.

We then asked which of two drugs to prefer in 13 randomized comparisons. On **serious reports coded Alzheimer’s dementia**, just two trials had full counts and one was informative. In that trial ParticleGAN picked the side with fewer reports and the measured model picked the other side. The odds ratio for ParticleGAN’s choice was 0.50 (0.008–9.57). The models agreed on 10 of 13 choices. **No clear win on any of the 13.** We kept ties and missing results in the budget and required at least two more clear wins than every other rule. No method qualified. [Choices](additional/choices_checked.csv) · [All 29 methods](additional/adjusted.csv) · [Drop a study or pair](additional/remove.csv)

## Where do the numbers come from?

We used the same 97 [randomized trial registrations](../trial_events/REPLAY.md) across the three diseases. Each project asked a different question. We started with 26 large placebo trials and followed up with 71 other trials, including trials with multiple doses and active comparisons. None matched the earlier project comparison. We selected studies using the intervention names, group descriptions and event labels in 40,836 registry records. This is a selected sample. We cannot infer how often these diagnoses occur across all trials.

* **The event matters.** Count a person once per term, using that term’s denominator in each group. Only 5 of the 71 additional trials supplied complete counts for the exact term. A missing term is unknown. Two zeros tell us nothing about direction. Similar labels, doses sharing a control and different time windows cannot be added as independent results.
* **Compare inside each trial.** A result below one favors the drug for that coded report. The 95% intervals come from [exact conditional odds](metabolic_math.py) assuming a shared odds ratio. Trial sizes, treatment allocation, safety populations and follow-up differ. Comparing pooled percentages can give a different answer. The figures don’t establish what happened to people who stopped treatment.
* **Keep the two searches separate.** The [initial screen](METABOLIC_PLAN.md) required lower rates in two or more trials and an upper 95% limit below one. A pooled estimate at or above one fell short. An inconclusive lower estimate or no information stayed unresolved. We also required a result stable to study removal and correction for 45 drug questions. We checked nine class questions separately. Neither test family gave a priority. The [follow-up](ADDITIONAL_PLAN.md) adjusted for two planned lung questions and 46 exploratory questions separately. We also adjusted across the 87 model comparisons. None passed. All use Holm correction. Combined estimates are descriptive.
* **Keep chemical identity separate from access.** We used the same checked small-molecule parent at 1 µM in each prompt. We repeated 40 prompts in the first search and 24 in the second across four tissue inputs. The comparison can use molecules beyond a single country’s drug list. It cannot show the concentration reached in a person or establish that a product is on sale. Peptides stayed in the target analysis.

[First trial arms](metabolic/protocols.csv) · [First counts](metabolic/counts.csv) · [Initial decisions](metabolic/decisions.csv) · [Other trial arms](additional/protocols.csv) · [Other counts](additional/fractions.csv) · [All estimates](additional/associations.csv) · [One study left out](additional/omissions.csv) · [Serious events and deaths](additional/exposure.csv)

## Check the analysis

From this directory, use the [current environment](RELEASE.md). The saved predictions, inputs and aggregate tables support these checks without downloading the model or collecting new outcomes.

```sh
export PYTHONPATH=..:../trial_effects
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B metabolic_panel.py --check
python -B metabolic_infer.py --check
python -B metabolic_rank.py --check
python -B metabolic_events.py --check
python -B metabolic_eval.py --check
python -B additional_panel.py --check
python -B additional_infer.py --check
python -B additional_rank.py --check
python -B additional_events.py --check
python -B additional_eval.py --check
python -B additional_pairs.py --check
python -B additional_family.py --check
python -B -m unittest test_metabolic test_metabolic_eval test_additional test_glucose_memory
```

To repeat inference, pass the pinned local CellGemma snapshot as a positional argument and `--wheel "$W"` to both inference scripts. The [original](metabolic/predictions.json) and [follow-up](additional/predictions.json) receipts identify the environment.

To recheck the registry extraction, set `LABELS` to the [label archive](../trial_events/REPLAY.md) and `AD` to a separate cache. Use the exact archived versions. The commands below stop on changed data. Omit `--fetch` for a populated cache.

```sh
python -B metabolic_panel.py "$LABELS" --check
python -B additional_panel.py "$LABELS" --check
python -B metabolic_events.py "$AD/events" --fetch --check
python -B additional_events.py "$AD/followup" --fetch --check
python -B glucose_memory_records.py "$AD/function" --fetch --check
python -B glucose_memory.py "$AD/function" --check
```
