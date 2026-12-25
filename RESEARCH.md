# Alzheimer’s · Which existing medicines might preserve memory and independence?

Our machine learning models simulate gene activity in brain cells from people with and without Alzheimer’s.

**10 of 193 medicines** had two lab readings within estimated blood levels. We counted medicines that shifted gene activity toward the pattern seen without Alzheimer’s. [How it works](https://difflabai.github.io/alz-perturb-gan/simulation.html#explained)

| Concentration | Closer on average |
|:--|--:|
| Higher | 1 of 10 |
| Lower | 0 of 10 |
| Both | 0 of 10 |

With pazopanib, the simulated gap narrowed by 0.0032% at the higher concentration and widened by 0.0549% at the lower one. [See all six runs](https://difflabai.github.io/alz-perturb-gan/simulation.html?drug=CHEMBL477772&runs=1#explore)

We averaged six simulations using drug responses from neural precursor cells. We didn’t measure memory or daily function.

## Results by medicine

We chose the first three medicines using only the higher concentration. We then checked the lower concentration across the full panel.

The percentages show the average change in the gap between simulated gene patterns. A plus sign means closer and a minus sign means farther apart.

| Medicine | Higher | Lower | Runs closer at both | Cell growth |
|:--|--:|--:|--:|:--|
| 1. [Pazopanib](https://difflabai.github.io/alz-perturb-gan/simulation.html?drug=CHEMBL477772&runs=1#explore) | +0.0032% | −0.0549% | 0 of 6 | No warning |
| 2. [Belinostat](https://difflabai.github.io/alz-perturb-gan/simulation.html?drug=CHEMBL408513&runs=1#explore) | −0.0344% | −0.0675% | 0 of 6 | Warning |
| 3. [Idelalisib](https://difflabai.github.io/alz-perturb-gan/simulation.html?drug=CHEMBL2216870&runs=1#explore) | −0.0397% | −0.0665% | 0 of 6 | No warning |

The six runs used overlapping training samples. The cell growth check cannot establish safety.

Lab measurements told us which genes rose or fell. We kept both concentrations fixed and varied how far the model moved in that direction. At 5% of the distance between the two observed group averages, 0 of 10 medicines moved closer at both levels. At the planned 10% shift, the count was 0. At 20%, it was 0.

[Original ranking](https://github.com/difflabai/alz-perturb-gan/blob/14bf83741c4b1aa0987bc5c839228a8af7ed208e/research/treatment/simulation/levels/high/ranks.csv) · [Compare all medicines](https://difflabai.github.io/alz-perturb-gan/simulation.html#explore) · [View the model checks](https://difflabai.github.io/alz-perturb-gan/simulation.html#checks)

## Drug search

### We picked galantamine. The benefit looks small.

**Thinking scores improved relative to placebo in all three trials we matched.** For people with mild to moderate Alzheimer’s dementia, each trial left open whether daily tasks got easier after about six months.

**A broader review found a 2-point advantage on a 100-point daily skills scale.** Nausea was more common with galantamine. Averaging similar trials beat ParticleGAN. [Compare the trials, review and side effects](research/treatment/current_v17/MATCHED_EVIDENCE.md)

![Differences from placebo on a 100-point daily skills scale were minus 0.5, plus 2.5 and plus 0.5. Each 95% interval includes no difference. A broader review estimated a small benefit.](docs/same-question.svg)

### Did we predict slower decline with donanemab?

**Our first forecast got the direction wrong.** Drug targets took us from 26 to 40 of 41 comparisons. In the larger trial both groups lost skills. People on donanemab lost less. Giving real trials more weight fixed our mistake. Brain swelling was a risk. [Check the benefit, risks and forecasts](research/treatment/current_v17/TARGET_FORECAST.md)

![Daily skills at 76 weeks. Predicted −0.62 and −0.87 points, revised to +0.27 and +0.37. Observed +1.71 and +1.22. Smaller trial uncertain.](docs/target-forecast.svg)

### Did one blood pressure drug stand out for memory?

**No clear winner.** Our model picked losartan over lisinopril. We matched people on their other blood pressure medicines and expanded follow-up from 3,296 to 5,744 people. The small difference in new thinking difficulties changed direction. Hydrochlorothiazide users recalled more words than losartan users. Most of the gap was already there when they learned the words. [Compare the survey with a direct trial](research/treatment/current_v17/BLOOD_PRESSURE.md)

![Ten of 15 comparisons had enough follow-up. Matching other medicines increased usable word test comparisons from five to eight. None passed every check.](docs/blood-pressure.svg)

### Fewer dementia reports didn’t mean better thinking.

**Our model picked linagliptin over glimepiride.** Fewer people on linagliptin had serious dementia reports. But when the same study tested thinking over about six years, roughly 28 in 100 in each group declined. We found no reason here to expect better memory. [Check the 30 trials](research/treatment/current_v17/MATCHED_REPORTS.md)

![Of 18 drug pairs, only one had a difference in serious dementia reports we could score. Changing one case left its direction unchanged. Measured thinking showed no clear benefit.](docs/matched-reports.svg)

### Two picks showed slower loss of daily skills.

**We found no new use for these drugs.** Of 39 medicines, our four picks included both with encouraging results for daily life. **Resveratrol** came first and **galantamine** fourth. Both results came from secondary trial measures. Fourteen drugs still lack a clear comparison.

**Would we trust the other picks? No.** Semagacestat ranked second. At the higher strength in its trial, people lost everyday skills faster. Our search paired ParticleGAN with Google’s CellGemma. With longer answers, ParticleGAN put galantamine fourth instead of fifth with measured tissue. Removing repeated genes changed all four picks. [Check all four](research/treatment/current_v17/FULL_DECODER.md) · [Earlier ranking](research/treatment/current_v17/SECOND_GENE.md) · [Five other comparisons](research/treatment/current_v17/COMPARATORS.md)

![Daily activity trials for our four picks. Resveratrol and galantamine showed less decline. Semagacestat raised a harm concern. Lanabecestat showed no clear benefit. The measured tissue ranking put galantamine fifth.](docs/daily-skills.svg)

### Did people leave because of adverse events?

**Semagacestat was a bad pick even at the lower dose.** At 100 mg, 121 of 507 left for this reason, versus 51 of 501 on placebo. That’s about **14 more people per 100**. For galantamine and resveratrol, the differences were too uncertain to settle the question. [Check all four picks](research/treatment/current_v17/COMPLETION.md).

![People leaving after an adverse event per 100. We estimated 13.7 more on semagacestat, 1.0 more on galantamine, 0.4 more on lanabecestat and 2.1 fewer on resveratrol. Only semagacestat’s interval excluded zero.](docs/completion.svg)

### Did the new ranking find more drugs that preserved daily skills?

**Galantamine rose from third to first, but the search still found only one of two encouraging results in this test.** One run stopped early. With a proposed fix, ParticleGAN also moved valproate from 23rd to third. We’d set it aside. It showed no overall benefit, and about nine more people per 100 stopped because of adverse events. [Check all four picks and the proposed fix](research/treatment/current_v17/RANK_TRANSFER.md). [The wider search](research/treatment/current_v17/PREFERENCES.md) kept galantamine third. Voting across proposals traded it for resveratrol and kept three warnings.

![The proposed fix put galantamine first, followed by raloxifene, valproate and elenbecestat. Semagacestat stayed out. Resveratrol rose from 27th to 18th, still below the four available places.](docs/rank-transfer.svg)

### Did people improve or stay the same?

**We found 11 more people stable or better, but only one more who improved.** In a small trial of sodium oligomannate, 42 of 83 improved versus 41 of 83 on placebo. Staying stable matters. Neither this trial nor a larger one showed a clear benefit for daily skills. We couldn’t verify current sales. [See how rivastigmine and galantamine did](research/treatment/current_v17/RESPONDERS.md).

![Out of 83 people per group, 42 improved, 35 stayed the same and 6 got worse on sodium oligomannate. On placebo the counts were 41, 25 and 17.](docs/response.svg)

### Can thinking tests predict everyday skills?

**We couldn’t predict the benefit reliably.** In 25 more trials, ParticleGAN got the direction right 13 times. Predicting no difference was just as useful. [Plasma exchange with albumin](research/treatment/current_v17/OUTSIDE.md) stood out in the patient results, but more people left the groups that also received immune globulin. We can’t tell which part helped. **Did the cell model help?** For 20 other drugs we asked CellGemma and ParticleGAN to estimate the gap in daily skills. [The average miss was 1.65 points out of 100](research/treatment/current_v17/MOLECULE_FORECAST.md). Assuming no difference missed by 1.67.

![Daily activity prediction error was 3.99 for ParticleGAN versus 3.89 for no difference. With at least 20 people in each group, it was 1.86 versus 1.85.](docs/outside.svg)

### Did our model spot a benefit from donepezil?

**It caught the direction and missed the size.** We found two overlooked comparisons. At 24 weeks people on donepezil scored about 3½ points better than those on placebo on a 100-point daily skills scale. Our forecasts were under one point. Each study still allowed no difference. In one study, more people left the donepezil group after an adverse event. [Check the trials and our separate galantamine results](research/treatment/current_v17/DAD.md)

![Donepezil at 24 weeks. We predicted 0.68 and 0.60 points above placebo. The studies reported 3.6 and 3.4 points. Both 95% intervals include zero.](docs/dad.svg)

### Did we pick the add-on that slowed loss of daily skills?

**Yes, in one comparison with placebo.** ParticleGAN and CellGemma picked vitamin E over memantine. A simpler method picked it too. People on vitamin E lost 3.15 fewer points on a 78-point daily activity scale than those on placebo. The direct comparison with memantine was inconclusive. Our pick changed when we entered the form in the capsule. This finding does not support starting supplements. [See the limits and safety concerns](research/treatment/current_v17/VITAMIN.md)

![On the daily activity scale, vitamin E preserved 3.15 points versus placebo, memantine 1.98 and the combination 1.76. Only the vitamin E interval excluded zero. All groups declined.](docs/vitamin.svg)

### Did people taking diabetes drugs report fewer thinking problems?

Our model chose **dapagliflozin** over sitagliptin. The trial gave no Alzheimer’s count. We saw no clear difference in new thinking problems among 467 people taking these types of drug. [Check the 11 trials and survey](research/treatment/current_v17/DIABETES_CHOICE.md) · [See the shorter thinking tests](research/treatment/current_v17/METABOLIC.md)

![One of 11 diabetes trials listed Alzheimer’s dementia. It reported zero in both groups. It compared empagliflozin with linagliptin.](docs/diabetes-choice.svg)

### Can the resveratrol result be repeated safely?

In a safety study of **resveratrol**, the daily activity score fell by **6.3 points versus 9.2 on placebo** over a year. This was a secondary finding. People on resveratrol also lost weight.

A smaller trial used a different regimen and was inconclusive. We’d check daily activities, weight and serious harms with the same formulation in an independent trial. The evidence doesn’t justify taking a supplement. [Review the evidence and risks](research/treatment/current_v17/EVERYDAY.md) **Resveratrol passed in one neuron culture** at about 6,300 times the average spinal fluid concentration of resveratrol in that trial. [Compare the two cell cultures](research/treatment/current_v17/SYNAPSE.md) · [Why the model couldn’t distinguish the forms](research/treatment/current_v17/RESVERATROL.md)

### No drug passed both lab checks.

Of **193 medicines**, only 10 had enough data. All 10 fell short. We still need more information for 183.

![Alzheimer’s. Of 193 medicines, 0 passed both checks, 10 fell short and 183 had too little data.](docs/decision.svg)

We also checked 68 pairs of drug levels in a separate analysis. They covered just 11 drugs. None passed the gene test at both levels. [Which tests are missing?](research/treatment/current_v17/PLATES.md) [Rosiglitazone trials](research/treatment/matched_trials/README.md)

1. **Gene activity.** Did the drug move gene activity away from the pattern we saw in brain cells from people with Alzheimer’s? We required a clear change at two drug levels within the estimated range in blood.
2. **Cell growth.** At similar levels, did cells grow at least 80% as much as cells without the drug?

We checked medicines listed in the US or Canada. We needed two reliable lab readings within the estimated blood range. The lower level had to be at most half the higher one. These lab tests can’t tell us whether a drug preserves memory or everyday independence. Drug levels in blood can differ from those in the brain. [How we compared medicines](research/treatment/exposure_gaps/PLAN.md)


[Find missing tests](https://difflabai.github.io/copd-perturb-gan/comparisons/#find?show=all&disease=alz) · [Compare all three diseases](https://difflabai.github.io/copd-perturb-gan/searches/) · [See the 16 Alzheimer’s plans for missing tests](https://difflabai.github.io/copd-perturb-gan/searches/#find?show=fits&disease=alz)

## Next experiment

### Why did we set trazodone aside?

Trazodone ranked near the top twice. In a separate test in brain cells, it lowered a form of amyloid by about **6%**. We had set a target of **20%**. Those cells came from just one person.

**What’s worth testing next?** Can a medicine keep mature brain cells working at drug levels that could reach the brain?

We found 18 medicines that changed gene activity in an initial test. Eight also had results from the brain cell study. None of the eight lowered amyloid (Aβ42) by 20%. Trazodone’s earlier gene result came at a level far above the [estimated blood level](research/treatment/repurpose/README.md#exposure-and-harm).

![Eight RNA hits also had human neuron measurements. None reduced Aβ42 to 80% of control. Trazodone reached 93.7% and irbesartan came closest at 82.6%.](docs/search.svg)

[How we decided](research/treatment/repurpose/README.md#the-neuron-check) · [Original measurements](research/treatment/repurpose/assays.csv)

## Model test

### Did training with ParticleGAN help?

**ParticleGAN 0.19.1 reproduced all 18 current fits.** For donors left out of training, the default model had 11.1% more error than a simple average when predicting the difference between brain cell groups. [What we fixed](research/treatment/current_v17/LABELS.md) · [See the errors and repeat the training](research/treatment/current_v17/RELEASE.md#run-the-current-training-comparison) The tissue profiles from ParticleGAN 0.19.0 matched exactly. [All 20 compound picks also stayed the same](research/treatment/current_v17/RIDGE.md). A simpler rule found 12 passes against our 11.

**Both lists found the same possible benefit with resveratrol.** On a separate five-drug test, both picked the same two misses. Two studies of rivastigmine patches found less decline with the higher strength. Our ingredient scores cannot tell strengths apart. [What changed with dose?](research/treatment/current_v17/COMPARATORS.md)

**Neither ParticleGAN run found a repeat gene change in ten picks.** Models using other cells found one, belinostat. Cell growth was low and the change didn’t hold up at a lower level. We could compare 169 medicines at one high lab level. Only eight had repeat measurements at two levels within the blood estimates. None passed. Eight is too few to compare lists of ten. Each of 33 methods picked ten from the same 169 medicines. We compared the first lab plate with the remaining plates together. Just two medicines showed a repeat signal. Neither passed on every plate. In a separate check, we compared the same samples with all three patterns. Both earlier matches held up. Both had growth warnings.

![Both ParticleGAN runs found zero repeat signals in ten picks. Models using one or two other cell types each found one. Both found belinostat, which had a growth warning.](docs/methods.svg)

[Which lower levels helped](#paired-levels) · [Compare five choices in human neurons](#wider-tests) · [See the repeat tests](#drug-readouts) · [Check the neuron studies](#tissue-check) · [Compare both trials](#matched-trials) · [Nilotinib and daily life](#nilotinib) · [Metformin and memory](#more-trials) · [Blood levels](#study-peaks) · [Compare other cells](#matched-cells) · [Follow people over time](#follow-up-groups) · [Check missing trial reports](#missing-reports) · [Compare two treatments](#active-comparisons) · [Compare within blood estimates](#blood-bands) · [Check large differences](#close-calls) · [Compare separate tests](#plate-references) · [Nicotinamide in people](#other-routes) · [Compare different amounts](#shared-placebo) · [Compare safety reports](#trial-events) · [Which tests can wait?](#split-studies) · [Four more studies](#new-screens) · [Compare drug-free samples](#solvent-repeats) · [Which signals repeat?](#repeat-pattern) · [What blood data could settle](#free-drug) · [Compare the extra lab](#borrow-cells) · [Compare all three patterns](#three-patterns) · [Check all 33 methods](research/treatment/shared_tests/README.md) · [Earlier single-reading chart](research/treatment/shared_tests/original.svg) · [What did the images add?](#image-counts) · [Amyloid and nerve cells](#other-screens) · [What the growth readings tell us](#growth-records) · [Sulindac and blood levels](#active-forms) · [Count the missing tests](#repeat-cost) · [Which ones need a repeat?](#repeat-value) · [Did the enzyme result repeat?](#second-reading) · [What did the early test miss?](#later-check) · [Can we skip the lower test?](#lower-dose) · [Did protein data help?](#proteins) · [Did the drug reach spinal fluid?](#exposure) · [Which levels still fit?](#blood-fit) · [What if the blood estimate changes?](#missing-tests)

## What did the models add?

**Lab repeats agreed on the drug order 54% of the time.** Guessing averages 50%. We could compare all 169 medicines side by side with another drug. The measurements were too inconsistent to trust a model to fill the gaps. [Did the order repeat?](research/treatment/plate_order/README.md)

**How reliable were the earlier rankings?** We put two medicines side by side at the same level and asked which moved gene activity further in the desired direction. The first row shows how often the lab repeated the order. The others show how often each model matched the lab.

![Lab repeats agreed on the order 54% of the time at the high level and 56% at lower levels. The two ParticleGAN runs agreed 50.0% and 51.5% of the time at the high level.](docs/order.svg)

**All 22 positive RNA results came from the same plate.** Five drugs ran on both plates. Using the repeats at 1 µM to estimate how much the plate mattered left only two positive results. Both our combined model and chemistry alone picked four of the original 22 in ten tries. Neither identified a treatment. [What we learned from the repeats](research/treatment/current_v17/CALIBRATION.md)

![Plate two had 22 of 36 positive results. Using differences at 1 µM left two. Shifting the other way gave plate one nine positives in 21 instead of zero.](docs/calibration-plates.svg)

**Adding reverse search cost us a lab signal.** Suloctidil fell from second to 340th out of 750. The first five missed every tau signal. In the separate test of daily activities, the new list found the same result with galantamine as the simpler searches. [Which drugs dropped out?](research/treatment/current_v17/INVERSE.md)

![Only seven of 13 tau signals could be ranked. The first was second with the forward model and chemistry but 249th with both directions.](docs/inverse.svg)

**We ranked all 1,516 drugs and missed every tau signal in our first five.** Our first signal ranked 195th. Using the first lab reading for both tau and cell energy found four in five. Using tau alone gave us five drugs with low cell energy. [Which comparisons did we recover?](research/treatment/current_v17/EXPANDED.md)

![Of 13 signals among 1,516 drugs, the best came 195th after we combined scores.](docs/expanded.svg)

**We still can’t confirm any of our first five picks in two neuron cultures.** Resveratrol ranked third of 52. It passed in one culture at about 6,300 times the average spinal fluid level in a human study. The other result is missing. [See every pick and the exposure gap](research/treatment/current_v17/SYNAPSE.md)

![Only resveratrol and C 646 passed one of the two culture tests. Eight of ten readings are missing at the chosen concentration.](docs/synapse.svg)

**Changing the notation changed the answer.** At the average level measured in spinal fluid, resveratrol ranked 14th of 52. Writing the same chemical structure another valid way dropped it to 42nd. The model can’t choose which form to test. [See what changed](research/treatment/current_v17/RESVERATROL.md)

![Among the same 51 other drugs, resveratrol fell from second at our original model concentration to 14th at its average spinal fluid level. Keeping that level fixed and changing how we wrote the same structure moved it to 42nd.](docs/resveratrol.svg)

**Candesartan deserves a closer look for people with high blood pressure and mild cognitive impairment.** Our model and an earlier study both picked it over lisinopril. People on candesartan finished a timed task faster. At a year the groups recalled almost the same number of words, and no clear advantage showed up in daily life. [Check the memory result](research/treatment/current_v17/MEMORY_PRESSURE.md)

![In CALIBREX, the candesartan group started lower on a word test. A year later the adjusted averages were 7.77 words with candesartan and 7.75 with lisinopril. More people left the lisinopril group.](docs/memory.svg)

**Two of four picks stayed on every list.** We used the shorter model answer and wrote the same 39 molecules three ways. Nicotinamide stayed first despite no clear daily benefit. Resveratrol stayed near the top. Averaging the three answers brought galantamine back into the first four. [Check all three lists](research/treatment/current_v17/NOTATION.md) · [Our rounding check](research/treatment/current_v17/PRECISION.md)

![The same molecule, lornoxicam, ranked second and 38th. Nicotinamide and resveratrol were always in the top four.](docs/notation.svg)

**Our model missed the difference between thinking and daily life.** In 41 trials, using thinking scores to predict daily skills was less accurate than assuming no difference between groups. Nicotinamide ranked first in our shorter cell model test. Its trial showed no clear benefit for daily activities. [Compare three medicines](research/treatment/current_v17/LINKED.md)

![Thinking scores favored all three medicines. Daily skills clearly declined more slowly only with donanemab in these studies. The model missed the size and sometimes the direction of the differences.](docs/linked.svg)

**In six more trials, we missed two warning signs.** Our forecasts slightly favored lanabecestat and an immune globulin product. The trial estimates went the other way, with considerable uncertainty. Thinking scores alone gave us little information about everyday skills. [See where the forecasts failed](research/treatment/current_v17/OTHER_TRIALS.md)

![In three examples the model underestimated the size of the trial differences. For lanabecestat it also missed the direction. That trial stopped early.](docs/other-trials.svg)

**Nine of 20 passed the tau checks, down from 11.** Eleven remained unclear. ParticleGAN proposed 16 extra compounds, including five that passed. A vote changed two picks and left the total at nine. A random forest got 12 passes and seven unclear results. [See the new choices](research/treatment/current_v17/SIGNED.md)

![The earlier tau rule had 11 passes. The wider search and the vote had nine each, with 11 unclear. The forest had 12 with seven unclear.](docs/signed.svg)

**Neither familiar tau hit could reach our original top five.** Nifedipine and daunorubicin passed both later checks. No mix of our 16 scores could put either in its group’s top five. Nine other familiar compounds still have unclear results. [What our search could reach](research/treatment/current_v17/ATTAINABLE.md)

![Of 115 lab passes, 52 could reach the top five in their group. The starting rules reached 39. The extra ParticleGAN proposals added none.](docs/attainable.svg)

**No confirmed pass in the new top five.** Four results were unclear. The three passes further down the list all had low cell energy in at least two human neuron readings. [See the five choices and the safety checks](research/treatment/current_v17/PRIOR_USE.md)

![One of the five missed the optical control and four were unclear. The original score found one pass.](docs/prior-use.svg)

**We checked 68 pairs of concentrations in 11 drugs. None passed.** The other drugs lacked two repeated levels we could compare with free blood estimates. [See what’s still missing](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/PLATES.md)

**Rosiglitazone didn’t show a consistent benefit.** Both ParticleGAN runs picked it. We recovered 2,168 scores for everyday skills. A small benefit at the lower amount in one trial didn’t hold up in the other. [Compare the two trials](#matched-trials)

**We checked the missing measurements.** We found 23 drugs with a repeated level within our blood estimates. Only 11 had two sufficiently different levels. More measurements at the same level can’t fill this gap. [Check each drug](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/PLATES.md)

**We could tell drugs apart more often using the lab’s control cells.** CellGemma matched 66% to the right gene changes, up from 45% with our brain model. A real first reading got 88%. This helps design a better test. It doesn’t tell us which drug protects memory. [See the 57 drugs](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/PREDICTIONS.md)

**One compound cleared both early Alzheimer’s cell tests. It missed the follow-up.** We compared 1,056 compounds. Dichlorophene lowered an amyloid marker twice but failed the later tau and cell energy check. [See where the other compounds fell short](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/AMYLOID.md)

**All three rankings picked the same four drugs. One beat placebo on our chosen memory test.** Galantamine also did better in a second trial. The models recovered a known result. We still need a new lead that protects daily life. [See the four results and their limits](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/TRIALS.md)

![Eleven drugs had two repeated concentrations. None passed the gene check even on average.](docs/repeat-levels.svg)

**ParticleGAN found 3 repeat gene signals in 20 picks. The first reading found 5.** Just 22 of 1,272 compounds were tested within the estimated blood limit. None of those 22 passed both readings. [See which signals disappeared](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/RETEST.md)

![Alzheimer’s repeat RNA hits in 20 choices. First reading 5, ParticleGAN 3 and fresh mixtures 2.](docs/retest-picks.svg)

**All 20 ParticleGAN picks changed the second tau reading. Only nine clearly passed the control.** Separately, nifedipine passed in six submissions. The neuron tests disagreed on cell health, and the lab amount was well above a measured blood peak. [Check all six readings](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/RECHECK.md)

![Among 20 ParticleGAN picks nine passed, two failed and nine were unclear. A model of the first reading found 11 passes.](docs/matched-retests.svg)

**Predicting interference separately gave us 11 clear tau results in 20, up from nine.** The other nine were unclear. The starting rule also got 11. No new medicine emerged. [Compare the tau readings and controls](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/COMPONENT.md)

![In 20 picks the earlier model got nine clear tau results, the combined model 11 and the starting rule 11. Nine new picks stayed unclear.](docs/test-components.svg)

**Extra training rounds left nine tau results unclear.** ParticleGAN kept 19 of its first 20 compounds. Eleven passed after one or four rounds. A random forest got 12 passes and seven unclear results. No new medicine emerged. [See why nine stayed unclear](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/ITERATION.md) [What limited the search?](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/CHOICE.md)

![Eleven of 20 passed after one or four rounds and nine remained unclear. A random forest had 12 passes, seven unclear and one failure.](docs/iteration.svg)

**The blood model picked up differences between people with and without Alzheimer’s. It couldn’t reliably predict who progressed.** We tested that question in 52 people with mild impairment. Adding either model to age and sex made the ordering slightly worse. [Compare diagnosis with later progression](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/BLOOD.md)

![In 51 people with recorded age, age and sex ordered 74% of pairs correctly. Adding ParticleGAN gave 73% and 71% in two runs.](docs/blood-test.svg)

**Two of 121 compounds repeated a blood RNA change. Neither passed the full test.** One, SGC-CBP30, came close enough to help check how we measure the response. It’s a research tool. [Compare the 121 drugs](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/BLOOD_DRUGS.md)

![Matching drugs in pairs on 107 shared drugs. Chance 50%, ParticleGAN and CellGemma 50.8%, another lab 64.2%, the other two donors 70.4%.](docs/blood-drugs.svg)

**The Alzheimer’s panel helped tell drugs apart in blood.** In a test on 128 drugs, ParticleGAN’s search matched the right drug over a rival 56.2% of the time. A simpler rule got 57.6%. One result depended on the choice of control. It didn’t repeat in the second group of people. [Compare the labs](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/SPIN.md)

![On 128 drugs the search scored 56.2% and the best simpler rule 57.6%. On 14 drugs, using blood measurements from another study scored 71.4%. A guess scores 50%.](docs/spin.svg)

**We found a reason to double-check falling tau.** Eight compounds had low activity in both bone cells and neurons and a separate survival test. All eight fell below half the control value. They came from just three chemical families. [Compare the cell checks](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/THREE.md)

**All nine flagged compounds looked good on amyloid. Seven had fewer than half as many surviving cells as the control.** This held across six new chemical families in one donor’s cells. A different lab found a weaker signal in the four compounds it checked. We’d require direct cell counts before trusting these marker changes. [Check the 121 added compounds and the other lab](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/SURVIVAL.md)

![In 121 compounds, seven of nine with both warnings fell below half survival, compared with two of 112 others. A different lab measured metabolism at a higher dose and none of four crossed its 50 percent toxicity cutoff.](docs/survival-check.svg)

![In 20 picks ParticleGAN found 11 low energy warnings in neurons. A cell count at 10 µM found 12. Neither result measures memory.](docs/three-checks.svg)

**The paired model missed all 13 drugs that lowered the tau ratio while keeping cell energy above our cutoff.** It got 80% of pairs right. The closest match ranked 11th in its group, and we had only five places per group. [Compare 20 picks](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/PAIRED.md)

![ParticleGAN E22 ordered 80% of tau and ATP pairs correctly, but found none of the 13 matches in its top 20. The simpler model found one.](docs/paired-models.svg)

**ParticleGAN found 10 second-test hits in 20 picks. A simple model picked 11.** Six compounds passed all four available readings. None had a verified match to the tested exposure in the brain. [See which six passed all four checks](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/FIRST.md)

![In 20 retests, ParticleGAN found ten hits, the simple model eleven and ParticleGAN without the first reading two.](docs/first-reading.svg)

**Earlier medicine list. All ten medicines tested at two amounts fell short.** Seven medicines from six families had enough matching measurements to compare. In 20 comparisons the two earlier ParticleGAN runs got 11 and eight right. Simple regression got 12. That’s too little data to choose a model. [Compare the models](https://difflabai.github.io/copd-perturb-gan/comparisons/#matching) · [Compare any pair](https://difflabai.github.io/copd-perturb-gan/comparisons/#compare?study=alz) · [Seven more at one amount](https://difflabai.github.io/copd-perturb-gan/comparisons/#gemma)

**What should we give CellGemma?** Control cells from the experiment helped. Adding ParticleGAN’s brain profile to those cells made little difference. Asking for a longer list changed the order again. [See the comparison](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/PREDICTIONS.md)

![Drug matching on the same plates. ParticleGAN with CellGemma 45%, control cells with CellGemma 66%, first lab reading 88%.](docs/gene-matching.svg)

**Neither bumetanide nor sildenafil moved up our list.** Even the lowest lab levels were far above our free blood estimates. Adding 19,490 genes to the bumetanide check didn’t change that decision. [See the wider test](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/TREATED.md)

**What did more trials tell us?** Only one of 15 small molecules had a clear positive result and five were unresolved. ParticleGAN with CellGemma found that one. The measured and compressed inputs did too. Donanemab slowed decline in two trials outside this small molecule test. [See all tests](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/TRIALS.md)

![With CellGemma all three inputs found 1 in 4. On target genes alone all found 0 in 5. Two ParticleGAN comparisons were open.](docs/more-trials.svg)

**ParticleGAN caught seven low-energy readings, up from four.** A simple cell count found 11 in 20 checks of its own. The best starting rule found eight. [See which changes helped](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/CONTROLLERS.md)

**How well can the search learn a known answer?** We made a score from its 16 inputs using alternating positive and negative weights. The generated rules got 84.9% of the artificial pairs right. The starting rule got 85.1%. [See the model checks](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/CONTROLLERS.md)

![In 20 checks, the first ParticleGAN search caught 4 warnings, the full reading with retention 7, the best starting rule 8 and cell count 11.](docs/controller-check.svg)

**We found six small gene signals in a neural cell line.** We couldn’t verify that any of the six reaches the needed active level in the human brain. We also found that our RNA filter hid 14 of 16 warnings for low cell counts. [See the six and the warnings](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/NEURAL.md)

**In 20 choices, chemical similarity found three of the 17 compounds that passed our amyloid and cell checks. ParticleGAN found none.** Five of its choices lowered the markers, but all five had too few surviving cells.

![105 of 1,056 passed the amyloid marker checks, 17 also retained enough cells, one passed the first tau and energy test, and none cleared both follow-ups.](docs/amyloid-check.svg)

**Cell counts helped spot low energy in neurons.** In 20 checks, counts from a different cell type flagged 11 compounds with low energy. ParticleGAN caught four. We’d keep measuring energy in neurons. [Compare the 20 checks](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/WARNINGS.md)

**The first neuron reading picked three repeat signals in five tries.** Chemistry picked one. The combined model picked none. On later tests, some of the drugs we would have skipped did well. None has shown a memory benefit here. [Compare five choices in human neurons](#wider-tests)

**The model learned the older brain samples better. It still missed all seven neuron signals in its first ten picks.** The first signal ranked 460th of 1,086. Using the first lab reading to choose five retests found three signals. [See where the signals ranked](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/CONTEXT.md)

**We expanded the neural test from six chemical families to 45.** None of the 46 additional compounds repeated the gene change at both amounts. ParticleGAN picked the stronger response 55.5% and 53.3% of the time. A simple average got 56.7% right. [Compare the tests](https://difflabai.github.io/copd-perturb-gan/comparisons/#batches) · [Which compounds counted?](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/measurement_plan/OUTSIDE.md)

**We fixed a scoring problem that pushed 43 medicines to the bottom.** With only ten measured results, every top-ten list includes the same drugs. For drugs with missing data, [46 tests would tell us how far apart the models scored](https://difflabai.github.io/copd-perturb-gan/comparisons/plan.html#alz).

**Restoring 90 drug measurements didn’t add new medicines to the test.** We had plenty of examples of how the same cell lines reacted to other compounds. None in the first stage of training repeated the gene change at both amounts. [What we could learn](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/measurement_plan/MATCHING.md) · [Earlier search](https://difflabai.github.io/copd-perturb-gan/comparisons/#proposals)

**We found a neuron signal that repeated in 53 people in Seattle.** Matching age and sex cut ParticleGAN’s error by 12% in the 48 people aged 80 or older. A simple average from comparable people was more accurate. We still need to test whether a drug that changes this signal can protect memory. [See the second study](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/SEATTLE.md) · [What changed with the release defaults?](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/DEFAULTS.md)

**Could more gene results settle the earlier ParticleGAN comparison?** No. One run picked mycophenolate mofetil, a drug with a growth warning. The simpler model using measured inputs picked ten drugs with no recorded warning. Even if every missing gene result favors ParticleGAN, the extra warning rules out switching. We could settle all 28 differences in gene hits between the ten-drug lists with 46 tests. That count stays at 46 even if we question every single miss. [Eleven shared tests from the two earlier searches](https://difflabai.github.io/copd-perturb-gan/comparisons/#find?show=both&disease=alz) · [Check the possible outcomes](https://difflabai.github.io/copd-perturb-gan/comparisons/plan.html#alz)

**For 139 of the 183, the lab tested only one usable level at any amount.** Most were above the blood estimate. For 38 others, every pair missed a required check. [See what’s missing](#missing-tests)

**Can we use a six-hour test to fill a gap?** It missed all eight later gene changes. The two early signals fell short at 24 hours. [Compare the same drug levels](#time-check)

**Could more data show that ParticleGAN chose better medicines?** Using measured cells instead of generated ones gave exactly the same ten picks in both runs. Across all 172 medicines, one other cell type predicted the gene changes better. [Compare all rankings](research/treatment/what_changes/MODELS.md)

**Vorinostat looked promising at first.** Gene activity moved in the right direction in all 12 control lines of developing nerve cells, but only two cleared our target. In a separate neuron test at the same level, none of eight pairs cleared it. [See the chart](#donor-check)

In the earlier search we used ParticleGAN 0.18.1 to combine four clues about each drug. We used its chemical structure, predictions from our trained models, Google’s CellGemma results and measurements in other cells. ParticleGAN also generated cell profiles for CellGemma. We saved each method’s ten choices before checking them against the lab results.

The earlier test counted a single gene result. The model using two other cell types found five in ten. ParticleGAN found one, then two. [Original scores](research/treatment/repurpose/performance.csv)

Using measured cell profiles in place of the generated ones left the repeat counts unchanged. [See the runs](research/treatment/shared_tests/methods.csv)

**What could we settle with one complete result?** Sorafenib is the last unknown in three comparisons. We’d need new gene and growth measurements. [Which comparisons?](research/treatment/what_changes/README.md)

**Can we predict what’s missing?** We hid 140 lower readings for 31 medicines. ParticleGAN and a simpler method each found three positive readings in ten picks. Only seven medicines had any hidden readings within the estimated blood range. [See the comparison](research/treatment/levels/README.md)

**Did a second lab help?** Metformin gave conflicting results. Pazopanib looked promising on average, but dropping one repeat could reverse the result. Even the lowest test was above a revised estimate of free pazopanib in blood. [What the new measurements show](research/treatment/neural/README.md)

**Tretinoin shows why we need nerve cell results.** One lab reported 96% and 100% of its control signal. A separate test counted 76% and 79% as many immature nerve cells at nearby amounts. Nine of 68 planned experiments have two readings in the growth panels. None of those panels tested nerve cells here. [Compare the tests](https://difflabai.github.io/copd-perturb-gan/growth-check/#find?disease=alz&drug=CHEMBL38)

**Can other cells fill the gap?** Only six medicines had enough data to check whether other cells could predict the result in neural progenitor cells. None gave us a positive case to test. [Check the evidence](research/treatment/paired_cells/README.md)

[How we combined the models](research/treatment/repurpose/README.md#what-particlegan-did)

### Could one reading save a second test?

**We still have trial comparisons for 52 of 183 medicines missing lab data.** We recovered separate scores before people switched between metformin and placebo. The trial remains too small to tell whether metformin helped memory. [Find a medicine](https://difflabai.github.io/alz-perturb-gan/trials.html#find) · [What the trials tell us](#recovered-trials)

**Did the lab test the same drug?** Two drugs still need a match between the forms in lab and blood records. [Check drug identities](#drug-form)

**Can a lower reading fill the gap?** For 7 medicines, the higher reading already missed the gene target. Adding only a lower reading cannot make that pair pass. [See which tests matter](research/treatment/exposure_gaps/README.md#which-level-first)

**We found two levels to test for 9 more medicines.** Another growth test raised concerns about 4 earlier plans. [Which tests are still worth doing?](#growth-data) · [Blood levels](research/treatment/exposure_gaps/README.md) · [Drug binding](research/treatment/media_limits/README.md)

**Did the original results hold up if we required two usable plates?** All ten medicines still fell short. Looking at records for rejected tests did not supply a pair for any of the 183 medicines still missing data. [Check the repeats](research/treatment/exposure_gaps/README.md#repeat-measurements)

**Did the individual plates agree?** At the original levels, eight of the ten medicines still missed on repeated plates. Two had mixed readings. The original study still counts all ten as misses. This time we recalculated the gene change on each plate. [Compare the readings](#individual)

**Can we use the rejected measurements?** No flagged brain cell sample filled a missing comparison. We found just one usable match to check this kind of measurement error. [Check the evidence](#flags)

### Did other cell tests find a lead?

**Five medicines met a separate cell target.** All five were tested at levels roughly 179 to 4,000 times the estimated free peak in blood. None of 175 compounds in both human nerve cell studies passed both tests. [Review the measurements](research/treatment/cell_checks/README.md)

### What did we find beyond the product lists?

**Laduviglusib looked promising on average. Most plates missed.** Six of 13 met the gene target at the higher level and five of 15 at the lower level. Only rucaparib had repeat readings at two levels within a blood estimate. It fell short. We still lack that comparison for the other 1,389 compounds. [See the repeat measurements](research/treatment/wider_plates/README.md)

## Earlier results

**For 139 of the 183 gaps, we found just one lab level.** A better blood estimate alone can’t supply the missing gene test. [Which tests can we compare?](research/treatment/source_check/README.md) · [Earlier blood studies](research/treatment/parent_levels/README.md)

**The memory lead weakened on follow-up.** Pantoprazole users recalled more words in one survey. A second survey followed 2,829 people and found no clear difference in new problems with memory, decisions or supervision. [Follow-up results](https://difflabai.github.io/alz-perturb-gan/follow.html) · [Exam comparisons](https://difflabai.github.io/alz-perturb-gan/exams.html) · [Methods and limits](research/treatment/daily_function/README.md)

These earlier analyses used different outcomes and candidate sets. Their results did not determine the order of medicines in the current search.

### In the lab

**Two of 227 compounds passed all three repeats**

**Losmapimod and AZD1981** met our targets for nerve cells and both types of supporting cells. The five compounds that looked best on nerve cell counts alone all fell short on supporting cells.

![Losmapimod and AZD1981 passed three of three later runs. Six other compounds passed two of three. The chart shows all eight.](docs/candidates.svg)

We counted rat cells under stress. The counts cannot tell us whether the cells still worked or whether either drug protects memory in people.

**Do human nerve cells keep working at drug levels that can safely reach the brain?**

[All 227 results](research/treatment/glia/README.md) · [Original screen](https://doi.org/10.1016/j.isci.2024.109454) · [Stricter checks](research/treatment/glia/stability.csv)

### In people

**Thinking and daily skills can change separately**

In a study of people using **rivastigmine patches**, 39 of 198 had worse daily living scores even as their thinking scores held steady or improved. Another 42 showed the opposite pattern.

![Of 198 people, 39 declined only on daily skills, 42 only on thinking, 82 on neither score and 35 on both.](docs/people.svg)

We need to measure both outcomes. The study had no untreated group, so we cannot tell how much the patch helped. Only 198 of 300 participants had results in this analysis.

**Which treatments preserve both thinking and independence in trials with a comparison group?**

[How we paired scores](research/treatment/rivastigmine/README.md) · [Original study](https://doi.org/10.1371/journal.pone.0182123) · [21 placebo comparisons and harms](research/treatment/trial_effects/TRIALS.md)

## Research approach

**Look for preserved memory and everyday independence together.** [Galantamine and donanemab](research/treatment/trial_effects/README.md) each showed less decline in both domains in different patient populations. Missing follow-up limits the first comparison. The second showed excess brain swelling or fluid accumulation. Neither establishes recovery of lost function.

[All 21 placebo comparisons and harms](research/treatment/trial_effects/TRIALS.md) · [Other human studies](research/treatment/human_use/README.md) · [Memory and function in the same people](research/treatment/rivastigmine/README.md)

Decide whether a treatment could protect neural function, improve symptoms or change an upstream cause. Connect the mechanism to human exposure and a realistic outcome. A [three-gene signal](research/treatment/vascular/share.md) tracked prior memory loss but weakened after accounting for pathology. [Immunized tissue](research/treatment/vascular/immunization/README.md) offered little support for using it to judge plaque clearance. An association with damage does not tell us whether to suppress that response.

[ParticleGAN, Google CellGemma and the trained networks](research/treatment/mechanisms/README.md) supplied inputs to [16 learned preferences](research/treatment/feedback/README.md). The first observation found as many later hits as the primary rule in the [additional 102 compounds](research/treatment/feedback/extension/README.md). A [dose forecast](research/treatment/glia/p38/model/README.md) often identified the drug and dose but failed to recover the measured ordering. [Human neuronal stimulation](research/treatment/plasticity/README.md) tests a second mechanism. Neither analysis establishes preservation of memory.

[Learning from the same screen](research/treatment/feedback/within/README.md) let one controller retain the single hit without the warning. Removing all neural forecasts preserved the hit. It passed in two of three later runs.

[CellGemma and the trained networks](research/treatment/transfer/README.md) chose the same compound as a chemical fingerprint rule. Its trial did not establish a daily function benefit.

**How the earlier screen worked.** A [human neuronal study](paper_watch/drug_screen/amyloid/README.md) measured amyloid secretion and survival for 1,258 entries in cells from one familial Alzheimer’s donor. We mapped 1,168 chemical parents and [held out whole families](paper_watch/drug_screen/amyloid_model/PROTOCOL.md). The [current search](research/PROTOCOL.md) also considers interventions outside neurons, existing medicines from any country, experimental agents and non-drug approaches.

## Candidate leaderboard

**Earlier screens.** These are the original model rankings. [Current follow-up decisions](research/treatment/README.md) use the later measurements.

The marketed-drug queue has 460 previously untested, identity-checked parents. Twenty-seven had a measured joint hit among their five closest chemical neighbors. Each positive vote depended on one neighbor. These ranks prioritize a blinded experiment. [All 460 ranks](paper_watch/drug_screen/amyloid_model/identity_checked_market.csv) · [Evidence for all 27](paper_watch/drug_screen/amyloid/model_supported.csv)

| Model rank | Marketed candidate | What determines the next decision |
| --- | --- | --- |
| 1 | Balsalazide disodium | Its neighbor betamipron passed the lower-concentration amyloid retest. The marketed prodrug is cleaved in the colon. Verify the active species and free brain exposure. |
| 2 | Benznidazole | Its only positive neighbor, nialamide, missed the amyloid retest. Test the candidate directly for neuronal protection. |
| 3 | Isocarboxazid | Shares the same nialamide evidence. Treat the two predictions as dependent when planning scarce assay slots. |

### Clinical references and other candidate classes

- **Available drug — memantine.** In a randomized add-on trial in moderate-to-severe Alzheimer’s, daily-function scores declined by 2.0 points with memantine and 3.4 with placebo over 24 weeks. It also preserved axon length in an amyloid-challenge culture. Use it as a functional comparator. For a repurposing hypothesis, efavirenz needs paired parent/metabolite measurements because its metabolite can injure neuronal connections. [Memantine trial](https://pubmed.ncbi.nlm.nih.gov/14734594/) · [Culture evidence and harms](paper_watch/functional_rescue/README.md) · [Efavirenz decision](paper_watch/functional_rescue/EFAVIRENZ.md)
- **Custom peptide reference — PRI-002.** This investigational oral D-peptide targets amyloid oligomers. The sponsor’s phase 2 topline report says the study met its safety endpoint and missed its primary efficacy endpoint, change in CDR-SB at 48 weeks. Use this known material to evaluate whether an oligomer assay tracks function. Any new analogue needs its own identity, exposure and neuronal-function measurements. [Phase 1b study](https://www.nature.com/articles/s41467-025-59295-z) · [Phase 2 topline](https://priavoid.com/2026/11/17/priavoid-announces-topline-phase-2-data-for-oral-all-d-peptide-pri-002-in-alzheimers-disease-at-ctad-2026/)
- **Supplement — alpha-tocopherol.** In TEAM-AD, people with mild-to-moderate disease on a cholinesterase inhibitor assigned vitamin E lost 3.15 fewer daily-function points than placebo on average (95% CI 0.92–5.39). Record the studied formulation and concomitant medicines when assessing transfer and harms. DHA supplementation provides a negative trial comparator for cognitive decline. [TEAM-AD](https://pubmed.ncbi.nlm.nih.gov/24381967/) · [DHA trial](https://pubmed.ncbi.nlm.nih.gov/21045096/)

## Benchmark leaderboard

Each row replays the original ten selections per held-out fold. A hit required Aβ42 at most 80% of vehicle, an Aβ42/Aβ40 ratio no higher than vehicle, and surviving-cell count at least 90% of vehicle. The 50 slots span five folds. The tissue came from one person. [Original selections and outcomes](paper_watch/drug_screen/amyloid_model/held_out.csv)

<!-- begin scored round -->

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Neighbors, amyloid and count | 7 / 50 | 0 |
| Neighbors, amyloid only | 4 / 50 | 0 |
| Ridge, amyloid and count | 3 / 50 | 0 |
| Ridge, amyloid only | 0 / 50 | 0 |

<!-- end scored round -->

At this budget random selection averaged 0.77 hits. The family-resampled 95% interval for the leading rule’s precision was 3.0%–24.6%, conditional on the fitted predictions. Resolving one mixture and rebuilding folds yielded 4/50, below the original five-hit threshold. Excluding registry-identified heterogeneous materials more broadly yielded 6/50 after refitting. Four of the original seven passed the lower-concentration amyloid retest, which lacked a second survival measurement. [Model comparison](paper_watch/drug_screen/amyloid_model/README.md) · [Identity sensitivity](paper_watch/drug_screen/amyloid_model/IDENTITIES.md) · [Retest results](paper_watch/drug_screen/amyloid/held_out_followup.csv)

<!-- begin follow-ups -->

### Lower-concentration retest

Pass the original joint screen and the 1 µM amyloid retest. The same frozen selections face a second concentration. The original investigators retested selected compounds and used a second clone from the same person. Survival was measured only in the first screen. Unresolved slots are primary hits without retest outcomes. [Source](paper_watch/drug_screen/amyloid/held_out_followup.csv) · [Registered lists](research/rounds/2026-12-05-amyloid-retest/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Neighbors, amyloid and count | 4 / 50 | 2 |
| Ridge, amyloid and count | 2 / 50 | 1 |
| Neighbors, amyloid only | 1 / 50 | 3 |
| Ridge, amyloid only | 0 / 50 | 0 |

### Neuron and glia preservation using CellGemma representations

All six margins met in at least two later runs. Retrospective family-held ranking. Drug-only text, measured and generated states use the same pool. Previous assay outcomes are known. [Source](research/treatment/cell_state/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-cell-state/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| First measured minimum margin | 2 / 5 | 0 |
| Model before cell input | 1 / 5 | 0 |
| Measured difference | 1 / 5 | 0 |
| Structure and model before cell input | 1 / 5 | 0 |
| Structure and joint fit difference | 1 / 5 | 0 |
| Training mean | 0 / 5 | 0 |
| Three chemical neighbors | 0 / 5 | 0 |
| Chemical kernel | 0 / 5 | 0 |
| Drug text | 0 / 5 | 0 |
| Reference input | 0 / 5 | 0 |
| Measured case input | 0 / 5 | 0 |
| Joint fit difference | 0 / 5 | 0 |
| Separate fit difference | 0 / 5 | 0 |
| Structure and drug text | 0 / 5 | 0 |
| Structure and reference input | 0 / 5 | 0 |
| Structure and measured case input | 0 / 5 | 0 |
| Structure and measured difference | 0 / 5 | 0 |
| Structure and separate fit difference | 0 / 5 | 0 |
| First measured neuron rescue | 0 / 5 | 0 |

### Alzheimer’s disease · retrieval of clinical development targets

Direct clinical precedence at Phase 2 or later, including preapproval and approval. Retrospective target prioritization on Open Targets 26.09. No qualifying record counts as a retrieval miss. A hit cannot establish therapeutic benefit. [Source](research/treatment/human_targets/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-clinical-targets/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Number of drugs | 13 / 20 | 0 |
| Reference expression | 6 / 20 | 0 |
| Joint ParticleGAN | 5 / 20 | 0 |
| Separate ParticleGAN | 4 / 20 | 0 |
| Measured change | 4 / 20 | 0 |
| Empirical reconstruction | 4 / 20 | 0 |
| Number of drugs and genetics | 4 / 20 | 0 |
| CellGemma residual | 3 / 20 | 0 |
| Separate ParticleGAN and CellGemma | 3 / 20 | 0 |
| Human genetics | 2 / 20 | 0 |
| Separate ParticleGAN and genetics | 2 / 20 | 0 |
| Measured change and genetics | 1 / 20 | 0 |

### Alzheimer’s · predict drug RNA across chemical families

Measured 24 h RNA opposition in NPC at 10 µM above 0.050385 (full precision in forecast.csv). Retrospective transfer to 78 reserved compounds after fitting to 384. One slot per compound. No evidence of functional benefit from RNA alone. [Source](research/treatment/mechanisms/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-family-transfer/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Linked with prefix | 3 / 10 | 0 |
| Training mean | 2 / 10 | 0 |
| Character counts | 2 / 10 | 0 |
| ChemBERTa | 2 / 10 | 0 |
| Assay networks | 2 / 10 | 0 |
| Combined chemistry | 2 / 10 | 0 |
| Linked with measured state | 2 / 10 | 0 |
| Linked with ParticleGAN | 2 / 10 | 0 |
| Fingerprint | 1 / 10 | 0 |
| CellGemma with ParticleGAN | 1 / 10 | 0 |
| Three neighbors | 0 / 10 | 0 |
| CellGemma prefix | 0 / 10 | 0 |

### Do the same compounds preserve supporting cells?

Neuron and glia thresholds met in at least two of three held repeats. Rat cell counts. Some examples from the study were known. These results do not measure memory. Retrospective export of ordered choices committed at 09472f4 before scoring. [Source](research/treatment/glia/README.md) · [Registered lists](research/rounds/2026-12-12-glia/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Minimum margin | 2 / 5 | 0 |
| MAPK14 annotation | 2 / 5 | 0 |
| Structure regression | 2 / 5 | 0 |
| Target regression | 2 / 5 | 0 |
| Equal kernel mixture | 2 / 5 | 0 |
| Neuron response | 0 / 5 | 0 |
| Tau and ATP networks | 0 / 5 | 0 |

### Neuron and glia counts using independent RNA profiles

All six margins met in at least two later runs. Retrospective comparison using 24-hour LINCS profiles. Complete chemical families are held out for prediction. The original endpoint measurements are known. [Source](research/treatment/lincs/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-lincs/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| First measured minimum margin | 2 / 5 | 0 |
| Training mean | 0 / 5 | 0 |
| Three chemical neighbors | 0 / 5 | 0 |
| Three RNA neighbors | 0 / 5 | 0 |
| Chemical kernel | 0 / 5 | 0 |
| RNA kernel | 0 / 5 | 0 |
| Chemistry plus RNA | 0 / 5 | 0 |
| Cell line count and agreement | 0 / 5 | 0 |
| Mixture with measured contrast | 0 / 5 | 0 |
| Mixture with ParticleGAN | 0 / 5 | 0 |
| Mixture with separate fits | 0 / 5 | 0 |
| First measured neuron rescue | 0 / 5 | 0 |

### Transfer from the tau screen to miR-132

At least 1.5 times the batch vehicle median and above every retained vehicle control. Primary analysis of new chemical structures. This is a reporter of RNA abundance. Retrospective export of ordered choices committed at c77fdb4 before scoring. [Source](research/treatment/mir132/README.md) · [Registered lists](research/rounds/2026-12-12-mir132/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Tau and ATP networks | 0 / 10 | 0 |
| Nearest confirmed tau hit | 0 / 10 | 0 |
| Five chemical neighbors | 0 / 10 | 0 |
| Chemical ridge | 0 / 10 | 0 |

### Neuron and glia preservation on the JUMP overlap

Two of three later repeats meet all six count thresholds. Retrospective family-held predictions. The two observed rules require screening the entire library. This measures counts in rat cell cultures. [Source](research/treatment/morphology/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-morphology/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Three image neighbors | 1 / 5 | 0 |
| Chemical kernel | 1 / 5 | 0 |
| First measured minimum margin | 1 / 5 | 0 |
| Training mean | 0 / 5 | 0 |
| Three chemical neighbors | 0 / 5 | 0 |
| Image kernel | 0 / 5 | 0 |
| Equal kernel mixture | 0 / 5 | 0 |
| Image response length | 0 / 5 | 0 |
| First measured neuron rescue | 0 / 5 | 0 |

### Alzheimer’s · RNA rules applied to a cell experiment

All six neuron and supporting-cell thresholds in two or more later runs. Retrospective with known assay results. Five distinct parents among 145 eligible compounds in 143 families. No functional retraining of the RNA rules. Prior rules use additional information. [Source](research/treatment/mechanisms/FUNCTION.md) · [Registered lists](research/rounds/2026-12-12-phenotype/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Measured six margins | 2 / 5 | 0 |
| Three neighbors | 1 / 5 | 0 |
| Fresh uniform | 1 / 5 | 0 |
| Development winner | 1 / 5 | 0 |
| Fresh uniform (seed 251) | 1 / 5 | 0 |
| Linked with ParticleGAN | 0 / 5 | 0 |
| Fingerprint | 0 / 5 | 0 |
| Combined chemistry | 0 / 5 | 0 |
| Linked with measured state | 0 / 5 | 0 |
| ParticleGAN 20 at 1200 | 0 / 5 | 0 |
| Initial draw | 0 / 5 | 0 |
| Elite mean | 0 / 5 | 0 |
| Supervised ridge | 0 / 5 | 0 |
| Gaussian | 0 / 5 | 0 |
| Controller settings | 0 / 5 | 0 |
| Restore variation | 0 / 5 | 0 |
| ParticleGAN 20 at 1200 (seed 251) | 0 / 5 | 0 |
| Initial draw (seed 251) | 0 / 5 | 0 |
| Elite mean (seed 251) | 0 / 5 | 0 |
| Supervised ridge (seed 251) | 0 / 5 | 0 |
| Gaussian (seed 251) | 0 / 5 | 0 |
| Controller settings (seed 251) | 0 / 5 | 0 |
| Restore variation (seed 251) | 0 / 5 | 0 |
| Development winner (seed 251) | 0 / 5 | 0 |
| Prior chemical fit | 0 / 5 | 0 |
| Prior linked fit | 0 / 5 | 0 |
| Prior measured fit | 0 / 5 | 0 |
| Prior reference state | 0 / 5 | 0 |

### Alzheimer’s · placebo comparisons by mapped target

Favorable active versus placebo contrast on a specified primary measure with nominal two-sided P below 0.05 or a 95% interval excluding no effect. Retrospective. ClinicalTrials.gov protocol snapshot processed 11 December 2026. One study per parent. A pass on one measure does not establish an overall benefit or tolerable safety. [Source](research/treatment/trial_effects/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-placebo/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Other indications | 2 / 5 | 1 |
| Study enrollment | 2 / 5 | 0 |
| Reference abundance | 1 / 5 | 0 |
| Number of drugs | 1 / 5 | 1 |
| Separate ParticleGAN | 0 / 5 | 1 |
| Joint ParticleGAN | 0 / 5 | 1 |
| Measured change | 0 / 5 | 1 |
| Empirical reconstruction | 0 / 5 | 1 |

### Alzheimer’s · placebo comparisons by small molecule

Favorable active versus placebo contrast on a specified primary measure with nominal two-sided P below 0.05 or a 95% interval excluding no effect. Retrospective. ClinicalTrials.gov protocol snapshot processed 11 December 2026. One study per parent. A pass on one measure does not establish an overall benefit or tolerable safety. [Source](research/treatment/trial_effects/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-placebo-molecules/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Other indications | 2 / 4 | 1 |
| Joint ParticleGAN with CellGemma | 2 / 4 | 0 |
| Measured state with CellGemma | 2 / 4 | 0 |
| Separate ParticleGAN | 1 / 4 | 0 |
| Joint ParticleGAN | 1 / 4 | 0 |
| Measured change | 1 / 4 | 1 |
| Empirical reconstruction | 1 / 4 | 0 |
| Reference abundance | 1 / 4 | 0 |
| Number of drugs | 1 / 4 | 1 |
| Study enrollment | 1 / 4 | 0 |
| Separate ParticleGAN with CellGemma | 1 / 4 | 0 |

### Alzheimer’s disease · transfer from two reference interventions

Favorable primary contrast with placebo on a fixed endpoint with two-sided P below 0.05 or a 95% interval excluding no effect. Retrospective transfer using representations of compounds and disease states. Same trials as the small molecule comparison. No credit for approval, trial phase or target annotation. [Source](research/treatment/transfer/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-pretrained/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Separate state with tau network only | 3 / 4 | 0 |
| CellGemma on separate ParticleGAN | 3 / 4 | 0 |
| CellGemma on joint ParticleGAN | 3 / 4 | 0 |
| CellGemma on measured state | 3 / 4 | 0 |
| CellGemma on reference state | 3 / 4 | 0 |
| ParticleGAN with CellGemma, ChemBERTa and tau network | 2 / 4 | 1 |
| Measured state with the same networks | 2 / 4 | 1 |
| Joint ParticleGAN with the same networks | 2 / 4 | 0 |
| Reference state with the same networks | 2 / 4 | 0 |
| Morgan similarity | 2 / 4 | 0 |
| Same target and action | 2 / 4 | 1 |
| Shared mechanism target | 2 / 4 | 1 |
| Measured state with CellGemma | 2 / 4 | 0 |
| Other indications | 2 / 4 | 1 |
| Before cell profile with the same networks | 1 / 4 | 0 |
| ChemBERTa and tau network | 1 / 4 | 1 |
| Separate state with ChemBERTa only | 1 / 4 | 1 |
| CellGemma before cell profile | 1 / 4 | 1 |
| Separate ParticleGAN with CellGemma | 1 / 4 | 0 |
| Separate ParticleGAN | 1 / 4 | 0 |
| Measured change | 1 / 4 | 1 |
| Study enrollment | 1 / 4 | 0 |
| ChemBERTa | 0 / 4 | 1 |
| Tau and viability network | 0 / 4 | 1 |

### Alzheimer’s disease · retrieval of human genetic support

Direct disease GWAS evidence with Locus-to-Gene score at least 0.5. Retrospective target prioritization on Open Targets 26.09. No qualifying record counts as a retrieval miss. A hit cannot establish therapeutic benefit. [Source](research/treatment/human_targets/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-risk-genes/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Separate ParticleGAN | 2 / 20 | 0 |
| Joint ParticleGAN | 2 / 20 | 0 |
| Measured change | 2 / 20 | 0 |
| Empirical reconstruction | 2 / 20 | 0 |
| Reference expression | 2 / 20 | 0 |
| CellGemma residual | 2 / 20 | 0 |
| Number of drugs | 1 / 20 | 0 |
| Separate ParticleGAN and CellGemma | 1 / 20 | 0 |

### Alzheimer’s · ParticleGAN decision weights

Same RNA outcome as the family test. Opposition above 0.050385 at 24 h in NPC at 10 µM. Full precision in forecast.csv. Retrospective. One fixed set of 16 preferences per rule. Ten slots among 78 reserved drugs. Identical family holdout to the RNA test, no independent replication. [Source](research/treatment/mechanisms/SEARCH.md) · [Registered lists](research/rounds/2026-12-12-search/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| ParticleGAN 20 at 750 | 3 / 10 | 0 |
| ParticleGAN 20 at 1200 | 3 / 10 | 0 |
| ParticleGAN 20 at 3000 | 3 / 10 | 0 |
| Elite mean | 3 / 10 | 0 |
| Controller settings | 3 / 10 | 0 |
| State removed | 3 / 10 | 0 |
| Measured state substitution | 3 / 10 | 0 |
| Restore variation (seed 251) | 3 / 10 | 0 |
| Linked with ParticleGAN | 2 / 10 | 0 |
| Linked with measured state | 2 / 10 | 0 |
| Combined chemistry | 2 / 10 | 0 |
| ParticleGAN 24 at 750 | 2 / 10 | 0 |
| ParticleGAN 24 at 1200 | 2 / 10 | 0 |
| ParticleGAN 24 at 3000 | 2 / 10 | 0 |
| Restore variation | 2 / 10 | 0 |
| Initial draw (seed 251) | 2 / 10 | 0 |
| Fingerprint | 1 / 10 | 0 |
| Initial draw | 1 / 10 | 0 |
| Fresh uniform | 1 / 10 | 0 |
| Gaussian | 1 / 10 | 0 |
| Supervised ridge | 1 / 10 | 0 |
| Development winner | 1 / 10 | 0 |
| Gaussian (seed 251) | 1 / 10 | 0 |
| Supervised ridge (seed 251) | 1 / 10 | 0 |
| Controller settings (seed 251) | 1 / 10 | 0 |
| Three neighbors | 0 / 10 | 0 |
| ParticleGAN 20 at 750 (seed 251) | 0 / 10 | 0 |
| ParticleGAN 20 at 1200 (seed 251) | 0 / 10 | 0 |
| ParticleGAN 20 at 3000 (seed 251) | 0 / 10 | 0 |
| ParticleGAN 24 at 750 (seed 251) | 0 / 10 | 0 |
| ParticleGAN 24 at 1200 (seed 251) | 0 / 10 | 0 |
| ParticleGAN 24 at 3000 (seed 251) | 0 / 10 | 0 |
| Fresh uniform (seed 251) | 0 / 10 | 0 |
| Elite mean (seed 251) | 0 / 10 | 0 |
| State removed (seed 251) | 0 / 10 | 0 |
| Measured state substitution (seed 251) | 0 / 10 | 0 |
| Development winner (seed 251) | 0 / 10 | 0 |

### Alzheimer’s · Five more measurements

Six neuron and glial thresholds in at least two of three later runs. Exploratory after seeing the five-slot results. Add a second list to the first five regression choices. Skip duplicates and fill to ten from the regression list. Same historical outcomes. [Source](research/treatment/feedback/within/COVERAGE.md) · [Registered lists](research/rounds/2026-12-13-coverage/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Initial measurement | 1 / 10 | 0 |
| Ridge + Initial measurement | 1 / 10 | 0 |
| Ridge + Other assays, ParticleGAN | 1 / 10 | 0 |
| Ridge + Half initial families, Elite mean | 1 / 10 | 0 |
| Ridge + Initial draws (251) | 1 / 10 | 0 |
| Ridge + Half initial families, Elite mean (251) | 1 / 10 | 0 |
| Ridge + Game settings within assay (251) | 1 / 10 | 0 |
| Ridge + Game settings within assay (251) / no_state | 1 / 10 | 0 |
| Supervised ridge | 0 / 10 | 0 |
| Ridge + Fixed linked | 0 / 10 | 0 |
| Ridge + Half initial families, Supervised ridge | 0 / 10 | 0 |
| Ridge + Other assays, ParticleGAN controller settings | 0 / 10 | 0 |
| Ridge + Elite mean | 0 / 10 | 0 |
| Ridge + Initial draws | 0 / 10 | 0 |
| Ridge + Fresh uniform | 0 / 10 | 0 |
| Ridge + Gaussian | 0 / 10 | 0 |
| Ridge + Game settings within assay | 0 / 10 | 0 |
| Ridge + Game settings within assay / no_state | 0 / 10 | 0 |
| Ridge + Game settings within assay / no_early | 0 / 10 | 0 |
| Ridge + Other assays, ParticleGAN controller settings (251) | 0 / 10 | 0 |
| Ridge + Elite mean (251) | 0 / 10 | 0 |
| Ridge + Fresh uniform (251) | 0 / 10 | 0 |
| Ridge + Gaussian (251) | 0 / 10 | 0 |
| Ridge + ParticleGAN within assay (251) | 0 / 10 | 0 |
| Ridge + ParticleGAN within assay (251) / no_state | 0 / 10 | 1 |
| Ridge + ParticleGAN within assay (251) / no_early | 0 / 10 | 0 |
| Ridge + Game settings within assay (251) / no_early | 0 / 10 | 0 |

### Alzheimer’s · Follow-up after an initial assay

Six neuron and glial thresholds in at least two of three later runs. Retrospective. Five of 123 parents in 121 families. Fit on two other assays without overlapping families. Known historical results. Numerical failures omitted and recorded. [Source](research/treatment/feedback/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-13-feedback/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Initial measurement | 1 / 5 | 0 |
| ParticleGAN | 1 / 5 | 0 |
| Elite mean | 1 / 5 | 0 |
| Supervised ridge | 1 / 5 | 0 |
| Refit without generated profiles | 1 / 5 | 0 |
| Elite mean (251) | 1 / 5 | 0 |
| Initial draws (251) | 1 / 5 | 0 |
| Supervised ridge (251) | 1 / 5 | 0 |
| Refit without generated profiles (251) | 1 / 5 | 0 |
| Fixed linked | 0 / 5 | 0 |
| RNA preferences | 0 / 5 | 0 |
| Initial draws | 0 / 5 | 0 |
| Fresh uniform | 0 / 5 | 0 |
| Gaussian | 0 / 5 | 0 |
| ParticleGAN controller settings | 0 / 5 | 0 |
| Refit without initial measurement | 0 / 5 | 0 |
| RNA preferences (251) | 0 / 5 | 0 |
| Fresh uniform (251) | 0 / 5 | 0 |
| Gaussian (251) | 0 / 5 | 0 |
| ParticleGAN controller settings (251) | 0 / 5 | 0 |
| Refit without initial measurement (251) | 0 / 5 | 0 |

### Alzheimer’s · Does regression need the neural forecasts?

Six neuron and glial thresholds in at least two of three later runs. Historical diagnostic. Refit ridge on the same families after removing forecast groups. Ten slots, including a pair of rankings trained on full and smaller development sets. [Source](research/treatment/feedback/within/INPUTS.md) · [Registered lists](research/rounds/2026-12-13-inputs/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Initial measurement | 1 / 10 | 0 |
| Smaller ridge / all forecasts | 1 / 10 | 0 |
| Smaller ridge / no generated profiles | 1 / 10 | 0 |
| Smaller ridge / no CellGemma | 1 / 10 | 0 |
| Smaller ridge / no neural forecasts | 1 / 10 | 0 |
| Paired ridge / no neural forecasts | 1 / 10 | 0 |
| Ridge / all forecasts | 0 / 10 | 0 |
| Paired ridge / all forecasts | 0 / 10 | 0 |
| Ridge / no generated profiles | 0 / 10 | 0 |
| Paired ridge / no generated profiles | 0 / 10 | 0 |
| Ridge / no CellGemma | 0 / 10 | 0 |
| Paired ridge / no CellGemma | 0 / 10 | 0 |
| Ridge / no neural forecasts | 0 / 10 | 0 |

### Alzheimer’s · Learn from the same assay

Six neuron and glial thresholds in at least two of three later runs. Historical outcomes known. Choose five from 123 held parents in 121 families. Fit on 69, select on 33 from the same assay. Failed fits recorded separately. [Source](research/treatment/feedback/within/DESIGN.md) · [Registered lists](research/rounds/2026-12-13-within/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Initial measurement | 1 / 5 | 0 |
| Other assays, ParticleGAN | 1 / 5 | 0 |
| Half initial families, Elite mean | 1 / 5 | 0 |
| Initial draws (251) | 1 / 5 | 0 |
| Half initial families, Elite mean (251) | 1 / 5 | 0 |
| Game settings within assay (251) | 1 / 5 | 0 |
| Game settings within assay (251) / no_state | 1 / 5 | 0 |
| Fixed linked | 0 / 5 | 0 |
| Supervised ridge | 0 / 5 | 0 |
| Half initial families, Supervised ridge | 0 / 5 | 0 |
| Other assays, ParticleGAN controller settings | 0 / 5 | 0 |
| Elite mean | 0 / 5 | 0 |
| Initial draws | 0 / 5 | 0 |
| Fresh uniform | 0 / 5 | 0 |
| Gaussian | 0 / 5 | 0 |
| Game settings within assay | 0 / 5 | 0 |
| Game settings within assay / no_state | 0 / 5 | 0 |
| Game settings within assay / no_early | 0 / 5 | 0 |
| Other assays, ParticleGAN controller settings (251) | 0 / 5 | 0 |
| Elite mean (251) | 0 / 5 | 0 |
| Fresh uniform (251) | 0 / 5 | 0 |
| Gaussian (251) | 0 / 5 | 0 |
| ParticleGAN within assay (251) | 0 / 5 | 0 |
| ParticleGAN within assay (251) / no_state | 0 / 5 | 1 |
| ParticleGAN within assay (251) / no_early | 0 / 5 | 0 |
| Game settings within assay (251) / no_early | 0 / 5 | 0 |

### Alzheimer’s · predicting a missing concentration

Measured 24-hour RNA opposition in NPC above 0.052280 at the available lower level nearest 1 µM. Full precision in the freeze. Retrospective masking of 31 listed drugs. Every method sees the same 10 µM reading and chooses ten drugs to measure. These are single laboratory readings. [Source](research/treatment/levels/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-15-levels/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| MCF7 | 4 / 10 | 0 |
| Random search | 4 / 10 | 0 |
| Gaussian search | 4 / 10 | 0 |
| Random search repeat | 4 / 10 | 0 |
| Mean | 3 / 10 | 0 |
| Copy 10 µM | 3 / 10 | 0 |
| Dose trend | 3 / 10 | 0 |
| Other cells | 3 / 10 | 0 |
| Trees | 3 / 10 | 0 |
| CellGemma drug | 3 / 10 | 0 |
| Best component | 3 / 10 | 0 |
| Ridge stack | 3 / 10 | 0 |
| Stack without generated cells | 3 / 10 | 0 |
| Best initial | 3 / 10 | 0 |
| Example mean | 3 / 10 | 0 |
| ParticleGAN 300 | 3 / 10 | 0 |
| ParticleGAN 750 | 3 / 10 | 0 |
| ParticleGAN | 3 / 10 | 0 |
| Best initial repeat | 3 / 10 | 0 |
| Example mean repeat | 3 / 10 | 0 |
| Gaussian search repeat | 3 / 10 | 0 |
| ParticleGAN repeat 750 | 3 / 10 | 0 |
| ParticleGAN repeat | 3 / 10 | 0 |
| Change in other cells | 2 / 10 | 0 |
| Regression | 2 / 10 | 0 |
| Assay networks | 2 / 10 | 0 |
| CellGemma measured | 2 / 10 | 0 |
| CellGemma generated | 2 / 10 | 0 |
| ParticleGAN repeat 300 | 2 / 10 | 0 |
| PC3 | 1 / 10 | 0 |
| Fingerprint | 1 / 10 | 0 |
| ChemBERTa | 1 / 10 | 0 |
| Combined neighbors | 1 / 10 | 0 |

### Alzheimer’s · finding listed medicines

Measured RNA opposition above 0.052280 at 24 hours in NPC at 10 µM. Full precision in freeze.json. Retrospective ranking of 172 listed drugs. All listed families excluded from fitting. Each method chooses ten. An RNA change alone cannot establish benefit. [Source](research/treatment/repurpose/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-15-products/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Joint transfer | 5 / 10 | 0 |
| Linked measured | 4 / 10 | 0 |
| Linked generated | 4 / 10 | 0 |
| PC3 | 4 / 10 | 0 |
| PC3 transfer | 4 / 10 | 0 |
| Other cells | 4 / 10 | 0 |
| ChemBERTa | 2 / 10 | 0 |
| CellGemma measured | 2 / 10 | 0 |
| MCF7 transfer | 2 / 10 | 0 |
| Full measured | 2 / 10 | 0 |
| Full generated | 2 / 10 | 0 |
| Regression | 2 / 10 | 0 |
| Regression without ParticleGAN | 2 / 10 | 0 |
| Example mean | 2 / 10 | 0 |
| Gaussian search | 2 / 10 | 0 |
| Example mean repeat | 2 / 10 | 0 |
| ParticleGAN 300 repeat | 2 / 10 | 0 |
| ParticleGAN 750 repeat | 2 / 10 | 0 |
| ParticleGAN repeat | 2 / 10 | 0 |
| Measured substitute repeat | 2 / 10 | 0 |
| Three neighbors | 1 / 10 | 0 |
| Assay networks | 1 / 10 | 0 |
| CellGemma generated | 1 / 10 | 0 |
| MCF7 | 1 / 10 | 0 |
| Random search | 1 / 10 | 0 |
| ParticleGAN 300 | 1 / 10 | 0 |
| ParticleGAN 750 | 1 / 10 | 0 |
| ParticleGAN | 1 / 10 | 0 |
| Gaussian search repeat | 1 / 10 | 0 |
| Measured substitute | 1 / 10 | 0 |
| Fingerprint | 0 / 10 | 0 |
| CellGemma drug | 0 / 10 | 0 |
| Random search repeat | 0 / 10 | 0 |

### Alzheimer’s · Amyloid cell measurement

Lower Aβ42 without a higher ratio and with retained cell count at 2 µM. Retrospective. Ten choices per method among 108 compounds with archived gene predictions and a parent match. An earlier study used some of these compounds. This does not measure clinical benefit. [Source](research/treatment/cell_checks/PLAN.md) · [Registered lists](research/rounds/2026-12-16-cells-amyloid/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Fingerprint | 0 / 10 | 0 |
| Three neighbors | 0 / 10 | 0 |
| ChemBERTa | 0 / 10 | 0 |
| Assay networks | 0 / 10 | 0 |
| CellGemma drug | 0 / 10 | 0 |
| CellGemma measured | 0 / 10 | 0 |
| CellGemma generated | 0 / 10 | 0 |
| Linked measured | 0 / 10 | 0 |
| Linked generated | 0 / 10 | 0 |
| PC3 | 0 / 10 | 0 |
| MCF7 | 0 / 10 | 0 |
| PC3 transfer | 0 / 10 | 0 |
| MCF7 transfer | 0 / 10 | 0 |
| Joint transfer | 0 / 10 | 0 |
| Full measured | 0 / 10 | 0 |
| Full generated | 0 / 10 | 0 |
| Other cells | 0 / 10 | 0 |
| Regression | 0 / 10 | 0 |
| Regression without ParticleGAN | 0 / 10 | 0 |
| Example mean | 0 / 10 | 0 |
| Gaussian search | 0 / 10 | 0 |
| Random search | 0 / 10 | 0 |
| ParticleGAN 300 | 0 / 10 | 0 |
| ParticleGAN 750 | 0 / 10 | 0 |
| ParticleGAN | 0 / 10 | 0 |
| Example mean repeat | 0 / 10 | 0 |
| Gaussian search repeat | 0 / 10 | 0 |
| Random search repeat | 0 / 10 | 0 |
| ParticleGAN 300 repeat | 0 / 10 | 0 |
| ParticleGAN 750 repeat | 0 / 10 | 0 |
| ParticleGAN repeat | 0 / 10 | 0 |
| Measured substitute | 0 / 10 | 0 |
| Measured substitute repeat | 0 / 10 | 0 |

### Alzheimer’s · Tau cell measurement

Lower tau ratio with retained ATP in both readings at 5 µM. Retrospective. Ten choices per method among 123 compounds with archived gene predictions and a parent match. An earlier study used some of these compounds. This does not measure clinical benefit. [Source](research/treatment/cell_checks/PLAN.md) · [Registered lists](research/rounds/2026-12-16-cells-tau/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| CellGemma drug | 2 / 10 | 0 |
| ChemBERTa | 1 / 10 | 0 |
| CellGemma measured | 1 / 10 | 0 |
| CellGemma generated | 1 / 10 | 0 |
| Fingerprint | 0 / 10 | 0 |
| Three neighbors | 0 / 10 | 0 |
| Assay networks | 0 / 10 | 0 |
| Linked measured | 0 / 10 | 0 |
| Linked generated | 0 / 10 | 0 |
| PC3 | 0 / 10 | 0 |
| MCF7 | 0 / 10 | 0 |
| PC3 transfer | 0 / 10 | 0 |
| MCF7 transfer | 0 / 10 | 0 |
| Joint transfer | 0 / 10 | 0 |
| Full measured | 0 / 10 | 0 |
| Full generated | 0 / 10 | 0 |
| Other cells | 0 / 10 | 0 |
| Regression | 0 / 10 | 0 |
| Regression without ParticleGAN | 0 / 10 | 0 |
| Example mean | 0 / 10 | 0 |
| Gaussian search | 0 / 10 | 0 |
| Random search | 0 / 10 | 0 |
| ParticleGAN 300 | 0 / 10 | 0 |
| ParticleGAN 750 | 0 / 10 | 0 |
| ParticleGAN | 0 / 10 | 0 |
| Example mean repeat | 0 / 10 | 0 |
| Gaussian search repeat | 0 / 10 | 0 |
| Random search repeat | 0 / 10 | 0 |
| ParticleGAN 300 repeat | 0 / 10 | 0 |
| ParticleGAN 750 repeat | 0 / 10 | 0 |
| ParticleGAN repeat | 0 / 10 | 0 |
| Measured substitute | 0 / 10 | 0 |
| Measured substitute repeat | 0 / 10 | 0 |

### Can a flagged bone sample predict a passing plate?

A hit means the gene score on other plates passed the target for one concentration. It cannot establish benefit in people. Each method chose ten of 73 medicines within the estimated blood range. We held out chemical families. Reordered runs and precision checks are diagnostics. [Source](research/treatment/flagged_samples/PLAN.md) · [Registered lists](research/rounds/2026-12-16-flag-bone/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Mean | 0 / 10 | 0 |
| Technical | 0 / 10 | 0 |
| Flagged | 0 / 10 | 0 |
| Solvent | 0 / 10 | 0 |
| Linear | 0 / 10 | 0 |
| Ridge | 0 / 10 | 0 |
| Trees | 0 / 10 | 0 |
| RNA | 0 / 10 | 0 |
| Fingerprint | 0 / 10 | 0 |
| ChemBERTa | 0 / 10 | 0 |
| Assays | 0 / 10 | 0 |
| Drug context | 0 / 10 | 0 |
| CellGemma | 0 / 10 | 0 |
| Generated linear | 0 / 10 | 0 |
| Generated context | 0 / 10 | 0 |
| All kernels | 0 / 10 | 0 |
| Best component | 0 / 10 | 0 |
| Uniform | 0 / 10 | 0 |
| Stack without generated | 0 / 10 | 0 |
| Stack | 0 / 10 | 0 |
| Example mean | 0 / 10 | 0 |
| Gaussian 300 | 0 / 10 | 0 |
| Gaussian 750 | 0 / 10 | 0 |
| Gaussian | 0 / 10 | 0 |
| Initial | 0 / 10 | 0 |
| Precision check 300 | 0 / 10 | 0 |
| Precision check 750 | 0 / 10 | 0 |
| Precision check | 0 / 10 | 0 |
| Random 300 | 0 / 10 | 0 |
| Random 750 | 0 / 10 | 0 |
| Random | 0 / 10 | 0 |
| Reordered 300 | 0 / 10 | 0 |
| Reordered 750 | 0 / 10 | 0 |
| Reordered | 0 / 10 | 0 |
| Example mean repeat | 0 / 10 | 0 |
| Gaussian repeat 300 | 0 / 10 | 0 |
| Gaussian repeat 750 | 0 / 10 | 0 |
| Gaussian repeat | 0 / 10 | 0 |
| Initial repeat | 0 / 10 | 0 |
| ParticleGAN repeat 300 | 0 / 10 | 0 |
| Precision check repeat 300 | 0 / 10 | 0 |
| Precision check repeat 750 | 0 / 10 | 0 |
| Precision check repeat | 0 / 10 | 0 |
| Random repeat 300 | 0 / 10 | 0 |
| Random repeat 750 | 0 / 10 | 0 |
| Random repeat | 0 / 10 | 0 |
| Reordered repeat 300 | 0 / 10 | 0 |
| Reordered repeat 750 | 0 / 10 | 0 |
| Reordered repeat | 0 / 10 | 0 |

### Can a flagged lung sample predict a passing plate?

A hit means the gene score on other plates passed the target for one concentration. It cannot establish benefit in people. Each method chose ten of 138 medicines within the estimated blood range. We held out chemical families. Reordered runs and precision checks are diagnostics. [Source](research/treatment/flagged_samples/PLAN.md) · [Registered lists](research/rounds/2026-12-16-flag-lung/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Drug context | 1 / 10 | 0 |
| CellGemma | 1 / 10 | 0 |
| Generated context | 1 / 10 | 0 |
| All kernels | 1 / 10 | 0 |
| ParticleGAN repeat 300 | 1 / 10 | 0 |
| Precision check repeat 300 | 1 / 10 | 0 |
| Precision check repeat | 1 / 10 | 0 |
| Mean | 0 / 10 | 0 |
| Technical | 0 / 10 | 0 |
| Flagged | 0 / 10 | 0 |
| Solvent | 0 / 10 | 0 |
| Linear | 0 / 10 | 0 |
| Ridge | 0 / 10 | 0 |
| Trees | 0 / 10 | 0 |
| RNA | 0 / 10 | 0 |
| Fingerprint | 0 / 10 | 0 |
| ChemBERTa | 0 / 10 | 0 |
| Assays | 0 / 10 | 0 |
| Generated linear | 0 / 10 | 0 |
| Best component | 0 / 10 | 0 |
| Uniform | 0 / 10 | 0 |
| Stack without generated | 0 / 10 | 0 |
| Stack | 0 / 10 | 0 |
| Example mean | 0 / 10 | 0 |
| Gaussian 300 | 0 / 10 | 0 |
| Gaussian 750 | 0 / 10 | 0 |
| Gaussian | 0 / 10 | 0 |
| Initial | 0 / 10 | 0 |
| Precision check 300 | 0 / 10 | 0 |
| Precision check 750 | 0 / 10 | 0 |
| Precision check | 0 / 10 | 0 |
| Random 300 | 0 / 10 | 0 |
| Random 750 | 0 / 10 | 0 |
| Random | 0 / 10 | 0 |
| Reordered 300 | 0 / 10 | 0 |
| Reordered 750 | 0 / 10 | 0 |
| Reordered | 0 / 10 | 0 |
| Example mean repeat | 0 / 10 | 0 |
| Gaussian repeat 300 | 0 / 10 | 0 |
| Gaussian repeat 750 | 0 / 10 | 0 |
| Gaussian repeat | 0 / 10 | 0 |
| Initial repeat | 0 / 10 | 0 |
| Precision check repeat 750 | 0 / 10 | 0 |
| Random repeat 300 | 0 / 10 | 0 |
| Random repeat 750 | 0 / 10 | 0 |
| Random repeat | 0 / 10 | 0 |
| Reordered repeat 300 | 0 / 10 | 0 |
| Reordered repeat 750 | 0 / 10 | 0 |
| Reordered repeat | 0 / 10 | 0 |

### Can we spot growth warnings in another lab? NCI and CTRP

A hit means the other lab’s median signal was below 80% of control when the preferred PRISM run was at least 80%. A high count finds problems, not treatments. Each list names ten of 104 held medicines, one level each. These same cross-project results appear in all three reports. The reordered run is a diagnostic. [Source](research/treatment/growth_transfer/PLAN.md) · [Registered lists](research/rounds/2026-12-16-growth/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Fingerprint | 10 / 10 | 0 |
| Assay networks | 10 / 10 | 0 |
| CellGemma measured | 10 / 10 | 0 |
| CellGemma generated | 10 / 10 | 0 |
| All representations | 10 / 10 | 0 |
| Uniform | 10 / 10 | 0 |
| Stack without generated | 10 / 10 | 0 |
| Initial | 10 / 10 | 0 |
| Example mean | 10 / 10 | 0 |
| Random search 300 | 10 / 10 | 0 |
| Gaussian search 300 | 10 / 10 | 0 |
| Random search | 10 / 10 | 0 |
| Gaussian search | 10 / 10 | 0 |
| Reordered diagnostic 300 | 10 / 10 | 0 |
| Reordered diagnostic 750 | 10 / 10 | 0 |
| Reordered diagnostic | 10 / 10 | 0 |
| Initial repeat | 10 / 10 | 0 |
| Example mean repeat | 10 / 10 | 0 |
| Random search repeat 300 | 10 / 10 | 0 |
| Gaussian search repeat 300 | 10 / 10 | 0 |
| Gaussian search repeat | 10 / 10 | 0 |
| ParticleGAN repeat 300 | 10 / 10 | 0 |
| ParticleGAN repeat 750 | 10 / 10 | 0 |
| ParticleGAN repeat | 10 / 10 | 0 |
| Distribution | 9 / 10 | 0 |
| Curve | 9 / 10 | 0 |
| Trees | 9 / 10 | 0 |
| ChemBERTa | 9 / 10 | 0 |
| CellGemma drug | 9 / 10 | 0 |
| Best component | 9 / 10 | 0 |
| Stack | 9 / 10 | 0 |
| Random search 750 | 9 / 10 | 0 |
| Gaussian search 750 | 9 / 10 | 0 |
| Random search repeat 750 | 9 / 10 | 0 |
| Gaussian search repeat 750 | 9 / 10 | 0 |
| Random search repeat | 9 / 10 | 0 |
| Ridge | 8 / 10 | 0 |
| Fraction low | 6 / 10 | 0 |
| Concentration | 4 / 10 | 0 |
| Concentration and source | 4 / 10 | 0 |
| Median | 4 / 10 | 0 |
| Highest level | 4 / 10 | 0 |
| Lowest PRISM median | 4 / 10 | 0 |
| Prevalence | 0 / 10 | 0 |

### Alzheimer’s · Tau aggregation

Same substance inhibits in both tau measurements with an inactive optical control. Retrospective, exact matches. Ten choices per method from 92 previously scored drugs. The models predicted gene changes. This test measures a different property. It cannot show a health benefit. [Source](research/treatment/original_screens/PLAN.md) · [Registered lists](research/rounds/2026-12-16-library-tau/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Fingerprint | 0 / 10 | 0 |
| Three neighbors | 0 / 10 | 0 |
| ChemBERTa | 0 / 10 | 0 |
| Assay networks | 0 / 10 | 1 |
| CellGemma drug | 0 / 10 | 0 |
| CellGemma measured | 0 / 10 | 0 |
| CellGemma generated | 0 / 10 | 0 |
| Linked measured | 0 / 10 | 0 |
| Linked generated | 0 / 10 | 0 |
| PC3 | 0 / 10 | 1 |
| MCF7 | 0 / 10 | 0 |
| PC3 transfer | 0 / 10 | 1 |
| MCF7 transfer | 0 / 10 | 0 |
| Joint transfer | 0 / 10 | 0 |
| Full measured | 0 / 10 | 0 |
| Full generated | 0 / 10 | 0 |
| Other cells | 0 / 10 | 1 |
| Regression | 0 / 10 | 0 |
| Regression without ParticleGAN | 0 / 10 | 0 |
| Example mean | 0 / 10 | 0 |
| Gaussian search | 0 / 10 | 0 |
| Random search | 0 / 10 | 1 |
| ParticleGAN 300 | 0 / 10 | 0 |
| ParticleGAN 750 | 0 / 10 | 0 |
| ParticleGAN | 0 / 10 | 0 |
| Example mean repeat | 0 / 10 | 0 |
| Gaussian search repeat | 0 / 10 | 0 |
| Random search repeat | 0 / 10 | 0 |
| ParticleGAN 300 repeat | 0 / 10 | 0 |
| ParticleGAN 750 repeat | 0 / 10 | 0 |
| ParticleGAN repeat | 0 / 10 | 0 |
| Measured substitute | 0 / 10 | 0 |
| Measured substitute repeat | 0 / 10 | 0 |

### Alzheimer’s · Amyloid precursor reporter

Active at 2 µM with more than 45% mean inhibition and inactive luciferase control for the same compound. Retrospective, exact matches. Ten choices per method from 32 previously scored drugs. The models predicted gene changes. This test measures a different property. It cannot show a health benefit. [Source](research/treatment/original_screens/PLAN.md) · [Registered lists](research/rounds/2026-12-16-library-translation/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| ChemBERTa | 1 / 10 | 0 |
| Assay networks | 1 / 10 | 0 |
| CellGemma drug | 1 / 10 | 0 |
| Linked measured | 1 / 10 | 0 |
| Linked generated | 1 / 10 | 0 |
| PC3 | 1 / 10 | 0 |
| PC3 transfer | 1 / 10 | 0 |
| Full generated | 1 / 10 | 0 |
| Regression | 1 / 10 | 0 |
| Regression without ParticleGAN | 1 / 10 | 0 |
| ParticleGAN 300 | 1 / 10 | 0 |
| Gaussian search repeat | 1 / 10 | 0 |
| Fingerprint | 0 / 10 | 0 |
| Three neighbors | 0 / 10 | 0 |
| CellGemma measured | 0 / 10 | 0 |
| CellGemma generated | 0 / 10 | 0 |
| MCF7 | 0 / 10 | 0 |
| MCF7 transfer | 0 / 10 | 0 |
| Joint transfer | 0 / 10 | 0 |
| Full measured | 0 / 10 | 0 |
| Other cells | 0 / 10 | 0 |
| Example mean | 0 / 10 | 0 |
| Gaussian search | 0 / 10 | 0 |
| Random search | 0 / 10 | 0 |
| ParticleGAN 750 | 0 / 10 | 0 |
| ParticleGAN | 0 / 10 | 0 |
| Example mean repeat | 0 / 10 | 0 |
| Random search repeat | 0 / 10 | 0 |
| ParticleGAN 300 repeat | 0 / 10 | 0 |
| ParticleGAN 750 repeat | 0 / 10 | 0 |
| ParticleGAN repeat | 0 / 10 | 0 |
| Measured substitute | 0 / 10 | 0 |
| Measured substitute repeat | 0 / 10 | 0 |

### Alzheimer’s · choosing by paired comparisons (History)

At 10 µM in NPC at 24 hours, the first plate and the other plates together must each clear the existing gene threshold. Retrospective. Ten picks from 93 compounds outside the product lists. Same cell, chemical family exclusions and held material rules. No measurement here demonstrates a treatment effect. [Source](research/treatment/plate_order/PLAN.md) · [Registered lists](research/rounds/2026-12-16-order-history/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Fingerprint | 0 / 10 | 0 |
| Three neighbors | 0 / 10 | 0 |
| ChemBERTa | 0 / 10 | 0 |
| Assay networks | 0 / 10 | 0 |
| CellGemma drug | 0 / 10 | 0 |
| CellGemma measured | 0 / 10 | 0 |
| CellGemma generated | 0 / 10 | 0 |
| Linked measured | 0 / 10 | 0 |
| Linked generated | 0 / 10 | 0 |
| PC3 | 0 / 10 | 0 |
| MCF7 | 0 / 10 | 0 |
| PC3 transfer | 0 / 10 | 0 |
| MCF7 transfer | 0 / 10 | 0 |
| Joint transfer | 0 / 10 | 0 |
| Full measured | 0 / 10 | 0 |
| Full generated | 0 / 10 | 0 |
| Other cells | 0 / 10 | 0 |
| Regression | 0 / 10 | 0 |
| Regression without ParticleGAN | 0 / 10 | 0 |
| Example mean | 0 / 10 | 0 |
| Gaussian search | 0 / 10 | 0 |
| Random search | 0 / 10 | 0 |
| ParticleGAN 300 | 0 / 10 | 0 |
| ParticleGAN 750 | 0 / 10 | 0 |
| ParticleGAN | 0 / 10 | 0 |
| Example mean repeat | 0 / 10 | 0 |
| Gaussian search repeat | 0 / 10 | 0 |
| Random search repeat | 0 / 10 | 0 |
| ParticleGAN 300 repeat | 0 / 10 | 0 |
| ParticleGAN 750 repeat | 0 / 10 | 0 |
| ParticleGAN repeat | 0 / 10 | 0 |
| Measured substitute | 0 / 10 | 0 |
| Measured substitute repeat | 0 / 10 | 0 |
| Constant | 0 / 10 | 0 |
| Best input for pairs | 0 / 10 | 0 |
| Average for pairs | 0 / 10 | 0 |
| Ridge for pairs | 0 / 10 | 0 |
| Pair search initial | 0 / 10 | 0 |
| Pair example mean | 0 / 10 | 0 |
| Pair Gaussian | 0 / 10 | 0 |
| Pair random | 0 / 10 | 0 |
| ParticleGAN for pairs 300 | 0 / 10 | 0 |
| ParticleGAN for pairs 750 | 0 / 10 | 0 |
| ParticleGAN for pairs | 0 / 10 | 0 |
| Pair measured substitute | 0 / 10 | 0 |
| Pair without other cells | 0 / 10 | 0 |
| Pair search initial repeat | 0 / 10 | 0 |
| Pair example mean repeat | 0 / 10 | 0 |
| Pair Gaussian repeat | 0 / 10 | 0 |
| Pair random repeat | 0 / 10 | 0 |
| ParticleGAN for pairs repeat 300 | 0 / 10 | 0 |
| ParticleGAN for pairs repeat 750 | 0 / 10 | 0 |
| ParticleGAN for pairs repeat | 0 / 10 | 0 |
| Pair measured substitute repeat | 0 / 10 | 0 |
| Pair without other cells repeat | 0 / 10 | 0 |

### Alzheimer’s · choosing by paired comparisons (Lower)

At the highest repeated predicted level per drug between 0.01 and 5 µM in NPC at 24 hours, the first plate and the other plates together must each clear the existing gene threshold. Retrospective. Ten picks from 31 listed medicines. Same cell, chemical family exclusions and held material rules. No measurement here demonstrates a treatment effect. Every method can see the 10 µM response. [Source](research/treatment/plate_order/PLAN.md) · [Registered lists](research/rounds/2026-12-16-order-lower/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Mean | 0 / 10 | 0 |
| Copy 10 µM | 0 / 10 | 0 |
| Dose trend | 0 / 10 | 0 |
| Other cells | 0 / 10 | 0 |
| PC3 | 0 / 10 | 0 |
| MCF7 | 0 / 10 | 0 |
| Change in other cells | 0 / 10 | 0 |
| Regression | 0 / 10 | 0 |
| Trees | 0 / 10 | 0 |
| Fingerprint | 0 / 10 | 0 |
| ChemBERTa | 0 / 10 | 0 |
| Assay networks | 0 / 10 | 0 |
| CellGemma drug | 0 / 10 | 0 |
| CellGemma measured | 0 / 10 | 0 |
| CellGemma generated | 0 / 10 | 0 |
| Combined neighbors | 0 / 10 | 0 |
| Best component | 0 / 10 | 0 |
| Ridge stack | 0 / 10 | 0 |
| Stack without generated cells | 0 / 10 | 0 |
| Best initial | 0 / 10 | 0 |
| Example mean | 0 / 10 | 0 |
| Random search | 0 / 10 | 0 |
| Gaussian search | 0 / 10 | 0 |
| ParticleGAN 300 | 0 / 10 | 0 |
| ParticleGAN 750 | 0 / 10 | 0 |
| ParticleGAN | 0 / 10 | 0 |
| Best initial repeat | 0 / 10 | 0 |
| Example mean repeat | 0 / 10 | 0 |
| Random search repeat | 0 / 10 | 0 |
| Gaussian search repeat | 0 / 10 | 0 |
| ParticleGAN repeat 300 | 0 / 10 | 0 |
| ParticleGAN repeat 750 | 0 / 10 | 0 |
| ParticleGAN repeat | 0 / 10 | 0 |
| Constant | 0 / 10 | 0 |
| Best input for pairs | 0 / 10 | 0 |
| Average for pairs | 0 / 10 | 0 |
| Ridge for pairs | 0 / 10 | 0 |
| Pair search initial | 0 / 10 | 0 |
| Pair example mean | 0 / 10 | 0 |
| Pair Gaussian | 0 / 10 | 0 |
| Pair random | 0 / 10 | 0 |
| ParticleGAN for pairs 300 | 0 / 10 | 0 |
| ParticleGAN for pairs 750 | 0 / 10 | 0 |
| ParticleGAN for pairs | 0 / 10 | 0 |
| Pair measured substitute | 0 / 10 | 0 |
| Pair without other cells | 0 / 10 | 0 |
| Pair search initial repeat | 0 / 10 | 0 |
| Pair example mean repeat | 0 / 10 | 0 |
| Pair Gaussian repeat | 0 / 10 | 0 |
| Pair random repeat | 0 / 10 | 0 |
| ParticleGAN for pairs repeat 300 | 0 / 10 | 0 |
| ParticleGAN for pairs repeat 750 | 0 / 10 | 0 |
| ParticleGAN for pairs repeat | 0 / 10 | 0 |
| Pair measured substitute repeat | 0 / 10 | 0 |
| Pair without other cells repeat | 0 / 10 | 0 |

### Alzheimer’s · choosing by paired comparisons (10 µM)

At 10 µM in NPC at 24 hours, the first plate and the other plates together must each clear the existing gene threshold. Retrospective. Ten picks from 169 listed medicines. Same cell, chemical family exclusions and held material rules. No measurement here demonstrates a treatment effect. [Source](research/treatment/plate_order/PLAN.md) · [Registered lists](research/rounds/2026-12-16-order-ten/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| PC3 | 1 / 10 | 0 |
| PC3 transfer | 1 / 10 | 0 |
| Joint transfer | 1 / 10 | 0 |
| Other cells | 1 / 10 | 0 |
| Fingerprint | 0 / 10 | 0 |
| Three neighbors | 0 / 10 | 0 |
| ChemBERTa | 0 / 10 | 0 |
| Assay networks | 0 / 10 | 0 |
| CellGemma drug | 0 / 10 | 0 |
| CellGemma measured | 0 / 10 | 0 |
| CellGemma generated | 0 / 10 | 0 |
| Linked measured | 0 / 10 | 0 |
| Linked generated | 0 / 10 | 0 |
| MCF7 | 0 / 10 | 0 |
| MCF7 transfer | 0 / 10 | 0 |
| Full measured | 0 / 10 | 0 |
| Full generated | 0 / 10 | 0 |
| Regression | 0 / 10 | 0 |
| Regression without ParticleGAN | 0 / 10 | 0 |
| Example mean | 0 / 10 | 0 |
| Gaussian search | 0 / 10 | 0 |
| Random search | 0 / 10 | 0 |
| ParticleGAN 300 | 0 / 10 | 0 |
| ParticleGAN 750 | 0 / 10 | 0 |
| ParticleGAN | 0 / 10 | 0 |
| Example mean repeat | 0 / 10 | 0 |
| Gaussian search repeat | 0 / 10 | 0 |
| Random search repeat | 0 / 10 | 0 |
| ParticleGAN 300 repeat | 0 / 10 | 0 |
| ParticleGAN 750 repeat | 0 / 10 | 0 |
| ParticleGAN repeat | 0 / 10 | 0 |
| Measured substitute | 0 / 10 | 0 |
| Measured substitute repeat | 0 / 10 | 0 |
| Constant | 0 / 10 | 0 |
| Best input for pairs | 0 / 10 | 0 |
| Average for pairs | 0 / 10 | 0 |
| Ridge for pairs | 0 / 10 | 0 |
| Pair search initial | 0 / 10 | 0 |
| Pair example mean | 0 / 10 | 0 |
| Pair Gaussian | 0 / 10 | 0 |
| Pair random | 0 / 10 | 0 |
| ParticleGAN for pairs 300 | 0 / 10 | 0 |
| ParticleGAN for pairs 750 | 0 / 10 | 0 |
| ParticleGAN for pairs | 0 / 10 | 0 |
| Pair measured substitute | 0 / 10 | 0 |
| Pair without other cells | 0 / 10 | 0 |
| Pair search initial repeat | 0 / 10 | 0 |
| Pair example mean repeat | 0 / 10 | 0 |
| Pair Gaussian repeat | 0 / 10 | 0 |
| Pair random repeat | 0 / 10 | 0 |
| ParticleGAN for pairs repeat 300 | 0 / 10 | 0 |
| ParticleGAN for pairs repeat 750 | 0 / 10 | 0 |
| ParticleGAN for pairs repeat | 0 / 10 | 0 |
| Pair measured substitute repeat | 0 / 10 | 0 |
| Pair without other cells repeat | 0 / 10 | 0 |

### Alzheimer’s · did the gene response repeat?

At 10 µM in NPC after 24 hours, the first plate and the remaining plates together must each clear the gene threshold. Retrospective comparison of 169 medicines with at least two usable plates. Frozen scores from the listed-drug search. Repeats in the same lab do not establish benefit in people. [Source](research/treatment/shared_tests/PLAN.md) · [Registered lists](research/rounds/2026-12-16-repeat/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| PC3 | 1 / 10 | 0 |
| PC3 transfer | 1 / 10 | 0 |
| Joint transfer | 1 / 10 | 0 |
| Other cells | 1 / 10 | 0 |
| Fingerprint | 0 / 10 | 0 |
| Three neighbors | 0 / 10 | 0 |
| ChemBERTa | 0 / 10 | 0 |
| Assay networks | 0 / 10 | 0 |
| CellGemma drug | 0 / 10 | 0 |
| CellGemma measured | 0 / 10 | 0 |
| CellGemma generated | 0 / 10 | 0 |
| Linked measured | 0 / 10 | 0 |
| Linked generated | 0 / 10 | 0 |
| MCF7 | 0 / 10 | 0 |
| MCF7 transfer | 0 / 10 | 0 |
| Full measured | 0 / 10 | 0 |
| Full generated | 0 / 10 | 0 |
| Regression | 0 / 10 | 0 |
| Regression without ParticleGAN | 0 / 10 | 0 |
| Example mean | 0 / 10 | 0 |
| Gaussian search | 0 / 10 | 0 |
| Random search | 0 / 10 | 0 |
| ParticleGAN 300 | 0 / 10 | 0 |
| ParticleGAN 750 | 0 / 10 | 0 |
| ParticleGAN | 0 / 10 | 0 |
| Example mean repeat | 0 / 10 | 0 |
| Gaussian search repeat | 0 / 10 | 0 |
| Random search repeat | 0 / 10 | 0 |
| ParticleGAN 300 repeat | 0 / 10 | 0 |
| ParticleGAN 750 repeat | 0 / 10 | 0 |
| ParticleGAN repeat | 0 / 10 | 0 |
| Measured substitute | 0 / 10 | 0 |
| Measured substitute repeat | 0 / 10 | 0 |

### Can we spot growth warnings in another lab? Sanger

A hit means the other lab’s median signal was below 80% of control when the preferred PRISM run was at least 80%. A high count finds problems, not treatments. Each list names ten of 34 held medicines, one level each. These same cross-project results appear in all three reports. The reordered run is a diagnostic. [Source](research/treatment/growth_transfer/PLAN.md) · [Registered lists](research/rounds/2026-12-16-sanger/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| All representations | 10 / 10 | 0 |
| ChemBERTa | 8 / 10 | 0 |
| Uniform | 8 / 10 | 0 |
| Initial | 8 / 10 | 0 |
| Random search | 8 / 10 | 0 |
| Reordered diagnostic 300 | 8 / 10 | 0 |
| Example mean repeat | 8 / 10 | 0 |
| Gaussian search repeat 300 | 8 / 10 | 0 |
| ParticleGAN repeat | 8 / 10 | 0 |
| Distribution | 7 / 10 | 0 |
| Curve | 7 / 10 | 0 |
| Ridge | 7 / 10 | 0 |
| Assay networks | 7 / 10 | 0 |
| CellGemma drug | 7 / 10 | 0 |
| CellGemma measured | 7 / 10 | 0 |
| CellGemma generated | 7 / 10 | 0 |
| Example mean | 7 / 10 | 0 |
| Random search 300 | 7 / 10 | 0 |
| Gaussian search 750 | 7 / 10 | 0 |
| Gaussian search | 7 / 10 | 0 |
| Reordered diagnostic 750 | 7 / 10 | 0 |
| Reordered diagnostic | 7 / 10 | 0 |
| Random search repeat 300 | 7 / 10 | 0 |
| Random search repeat 750 | 7 / 10 | 0 |
| ParticleGAN repeat 300 | 7 / 10 | 0 |
| Fingerprint | 6 / 10 | 0 |
| Stack | 6 / 10 | 0 |
| Gaussian search 300 | 6 / 10 | 0 |
| Random search 750 | 6 / 10 | 0 |
| Initial repeat | 6 / 10 | 0 |
| Gaussian search repeat 750 | 6 / 10 | 0 |
| Random search repeat | 6 / 10 | 0 |
| Gaussian search repeat | 6 / 10 | 0 |
| ParticleGAN repeat 750 | 6 / 10 | 0 |
| Fraction low | 5 / 10 | 0 |
| Stack without generated | 5 / 10 | 0 |
| Concentration | 4 / 10 | 0 |
| Concentration and source | 4 / 10 | 0 |
| Highest level | 4 / 10 | 0 |
| Median | 3 / 10 | 0 |
| Trees | 3 / 10 | 0 |
| Best component | 3 / 10 | 0 |
| Lowest PRISM median | 3 / 10 | 0 |
| Prevalence | 0 / 10 | 0 |

### Alzheimer’s · beyond two product directories

First and remaining plates both exceed the gene cutoff at 10 µM after 24 hours in NPC. Missing or held repeats remain unknown. Retrospective. Ten picks per method among 93 previously ranked compounds with a catalog approval history but no product match in the two databases. This does not test current supply or clinical benefit. [Source](research/treatment/wider_plates/PLAN.md) · [Registered lists](research/rounds/2026-12-16-wider/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Fingerprint | 0 / 10 | 0 |
| Three neighbors | 0 / 10 | 0 |
| ChemBERTa | 0 / 10 | 0 |
| Assay networks | 0 / 10 | 0 |
| CellGemma drug | 0 / 10 | 0 |
| CellGemma measured | 0 / 10 | 0 |
| CellGemma generated | 0 / 10 | 0 |
| Linked measured | 0 / 10 | 0 |
| Linked generated | 0 / 10 | 0 |
| PC3 | 0 / 10 | 0 |
| MCF7 | 0 / 10 | 0 |
| PC3 transfer | 0 / 10 | 0 |
| MCF7 transfer | 0 / 10 | 0 |
| Joint transfer | 0 / 10 | 0 |
| Full measured | 0 / 10 | 0 |
| Full generated | 0 / 10 | 0 |
| Other cells | 0 / 10 | 0 |
| Regression | 0 / 10 | 0 |
| Regression without ParticleGAN | 0 / 10 | 0 |
| Example mean | 0 / 10 | 0 |
| Gaussian search | 0 / 10 | 0 |
| Random search | 0 / 10 | 0 |
| ParticleGAN 300 | 0 / 10 | 0 |
| ParticleGAN 750 | 0 / 10 | 0 |
| ParticleGAN | 0 / 10 | 0 |
| Example mean repeat | 0 / 10 | 0 |
| Gaussian search repeat | 0 / 10 | 0 |
| Random search repeat | 0 / 10 | 0 |
| ParticleGAN 300 repeat | 0 / 10 | 0 |
| ParticleGAN 750 repeat | 0 / 10 | 0 |
| ParticleGAN repeat | 0 / 10 | 0 |
| Measured substitute | 0 / 10 | 0 |
| Measured substitute repeat | 0 / 10 | 0 |

### Can neuron RNA identify repeatable cell counts?

All six margins met in at least two later runs. Retrospective. Same 105 compounds for every method, with five slots each. Historical outcomes. Cell tests only. [Source](research/treatment/drug_readouts/PLAN.md) · [Registered lists](research/rounds/2026-12-17-drug-readouts/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Measured first run | 2 / 5 | 0 |
| Tissue + CellGemma | 1 / 5 | 0 |
| Tissue + CellGemma + ParticleGAN | 1 / 5 | 0 |
| Bumetanide | 0 / 5 | 0 |
| CellGemma case | 0 / 5 | 0 |
| CellGemma control | 0 / 5 | 0 |
| CellGemma drug text | 0 / 5 | 0 |
| CellGemma generated | 0 / 5 | 0 |
| CellGemma measured | 0 / 5 | 0 |
| Chemistry | 0 / 5 | 0 |
| Chemistry + RNA | 0 / 5 | 0 |
| Coverage | 0 / 5 | 0 |
| Disease reversal | 0 / 5 | 0 |
| ParticleGAN reversal | 0 / 5 | 0 |
| RNA | 0 / 5 | 0 |
| RNA + conditional model | 0 / 5 | 0 |
| RNA + measured cells | 0 / 5 | 0 |
| RNA + separate models | 0 / 5 | 0 |
| Sildenafil 10 | 0 / 5 | 0 |
| Sildenafil 100 | 0 / 5 | 0 |
| Sildenafil 25 | 0 / 5 | 0 |
| Sildenafil 50 | 0 / 5 | 0 |
| Sildenafil 75 | 0 / 5 | 0 |
| Three neighbors | 0 / 5 | 0 |
| Training mean | 0 / 5 | 0 |

### Alzheimer’s · using each medicine’s blood estimate

Both the first plate and the remaining plates combined must clear the earlier direct gene threshold at both levels after 24 hours in NPC. Historical sensitivity check. Ten picks among 10 medicines. Kept the original pairs and used fewer reference cell lines only for new comparisons where needed. Every method covers all ten medicines, so hit counts must tie. No treatment inference. [Source](research/rounds/2026-12-17-individual-limits/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-17-individual-limits/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Direct ridge | 0 / 10 | 0 |
| Full ridge | 0 / 10 | 0 |
| Mean | 0 / 10 | 0 |
| Median | 0 / 10 | 0 |
| ParticleGAN 22 | 0 / 10 | 0 |
| ParticleGAN 251 | 0 / 10 | 0 |

### Alzheimer’s · repeated changes at two lower levels

At two exact concentrations no higher than 1.25 µM in NPC at 24 hours, the first plate and the remaining plates together must each clear the direct gene threshold at both levels. Retrospective. Ten picks among 17 listed drugs with two repeated levels in at least three other cell lines. Listed families withheld. Blood estimates, growth and patient benefit are separate questions. [Source](research/treatment/matched_cells/PLAN.md) · [Registered lists](research/rounds/2026-12-17-matched-cells/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Example mean 22 | 0 / 10 | 0 |
| Starting examples 22 | 0 / 10 | 0 |
| Gaussian 22 | 0 / 10 | 0 |
| Uniform 22 | 0 / 10 | 0 |
| Step 300 22 | 0 / 10 | 0 |
| Step 750 22 | 0 / 10 | 0 |
| ParticleGAN 22 | 0 / 10 | 0 |
| Remove new 22 | 0 / 10 | 0 |
| Measured 22 | 0 / 10 | 0 |
| Example mean 251 | 0 / 10 | 0 |
| Starting examples 251 | 0 / 10 | 0 |
| Gaussian 251 | 0 / 10 | 0 |
| Uniform 251 | 0 / 10 | 0 |
| Step 300 251 | 0 / 10 | 0 |
| Step 750 251 | 0 / 10 | 0 |
| ParticleGAN 251 | 0 / 10 | 0 |
| Remove new 251 | 0 / 10 | 0 |
| Measured 251 | 0 / 10 | 0 |
| Old ridge 25% | 0 / 10 | 0 |
| New ridge 25% | 0 / 10 | 0 |
| Combined ridge 25% | 0 / 10 | 0 |
| Old ridge 50% | 0 / 10 | 0 |
| New ridge 50% | 0 / 10 | 0 |
| Combined ridge 50% | 0 / 10 | 0 |
| Old ridge 75% | 0 / 10 | 0 |
| New ridge 75% | 0 / 10 | 0 |
| Combined ridge 75% | 0 / 10 | 0 |
| Old ridge | 0 / 10 | 0 |
| New ridge | 0 / 10 | 0 |
| Combined ridge | 0 / 10 | 0 |
| Average old | 0 / 10 | 0 |
| Average new | 0 / 10 | 0 |
| Average all | 0 / 10 | 0 |
| High level | 0 / 10 | 0 |
| Available lines | 0 / 10 | 0 |
| Best line | 0 / 10 | 0 |
| Fingerprint | 0 / 10 | 0 |
| Three neighbors | 0 / 10 | 0 |
| ChemBERTa | 0 / 10 | 0 |
| Assay networks | 0 / 10 | 0 |
| CellGemma drug | 0 / 10 | 0 |
| CellGemma measured | 0 / 10 | 0 |
| CellGemma generated | 0 / 10 | 0 |
| Linked measured | 0 / 10 | 0 |
| Linked generated | 0 / 10 | 0 |
| Other cells | 0 / 10 | 0 |
| Median | 0 / 10 | 0 |
| Mean | 0 / 10 | 0 |
| First | 0 / 10 | 0 |
| Rest | 0 / 10 | 0 |
| Generated | 0 / 10 | 0 |
| Share positive | 0 / 10 | 0 |

### Alzheimer’s · can we use one drug concentration?

At one concentration after 24 hours in NPC, the first RNA plate and the remaining plates combined must each beat the original gene threshold. Historical check. Each method picks 7 of 7 drugs without an eligible pair. All seven drugs must appear in each list. This tests a prediction. Passing at one concentration cannot establish a two-level signal or a treatment benefit. [Source](research/rounds/2026-12-17-matched-gemma/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-17-matched-gemma/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| CellGemma drug | 0 / 7 | 0 |
| CellGemma generated | 0 / 7 | 0 |
| CellGemma measured | 0 / 7 | 0 |
| CellGemma only | 0 / 7 | 0 |
| Direct ridge | 0 / 7 | 0 |
| Full ridge | 0 / 7 | 0 |
| Gaussian 22 | 0 / 7 | 0 |
| Gaussian 251 | 0 / 7 | 0 |
| Mean | 0 / 7 | 0 |
| Median | 0 / 7 | 0 |
| ParticleGAN 22 | 0 / 7 | 0 |
| ParticleGAN 251 | 0 / 7 | 0 |
| Reference ridge | 0 / 7 | 0 |
| Uniform 22 | 0 / 7 | 0 |
| Uniform 251 | 0 / 7 | 0 |
| Without CellGemma 22 | 0 / 7 | 0 |
| Without CellGemma 251 | 0 / 7 | 0 |

### Repeat tau change with preserved ATP at 5 µM

Tau ratio Z below −2 and ATP Z at least −1 on both readings. Retrospective. Five slots per method for the same 1086 compounds. Whole chemical families withheld. All drug RNA profiles within a factor of two of the reference level. Historical outcomes. [Source](research/treatment/wider_tests/PLAN.md) · [Registered lists](research/rounds/2026-12-17-wider-tests/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| CellGemma prefix | 1 / 5 | 0 |
| Chemistry | 1 / 5 | 0 |
| Chemistry + RNA | 1 / 5 | 0 |
| RNA | 1 / 5 | 0 |
| CellGemma generated | 0 / 5 | 0 |
| CellGemma measured | 0 / 5 | 0 |
| Combined with ParticleGAN | 0 / 5 | 0 |
| Combined with measured cells | 0 / 5 | 0 |
| Coverage | 0 / 5 | 0 |
| Disease reversal | 0 / 5 | 0 |
| ParticleGAN reversal | 0 / 5 | 0 |
| Three neighbors | 0 / 5 | 0 |
| Training mean | 0 / 5 | 0 |

### Alzheimer’s · can training at lower amounts help?

At the lowest earlier test amount below the original training range for each drug in NPC, the first plate and the combined remaining plates must both clear the direct gene threshold after 24 hours. Historical replay using 4 drugs. Each method gets 4 choices with the previous and expanded training data. This is a single-amount check. Every list contains all four drugs. [Source](research/rounds/2026-12-18-lower-amounts/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-18-lower-amounts/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| CellGemma drug · lower | 0 / 4 | 0 |
| CellGemma drug · previous | 0 / 4 | 0 |
| CellGemma generated · lower | 0 / 4 | 0 |
| CellGemma generated · previous | 0 / 4 | 0 |
| CellGemma measured · lower | 0 / 4 | 0 |
| CellGemma measured · previous | 0 / 4 | 0 |
| CellGemma only · lower | 0 / 4 | 0 |
| CellGemma only · previous | 0 / 4 | 0 |
| Direct ridge · lower | 0 / 4 | 0 |
| Direct ridge · previous | 0 / 4 | 0 |
| Full ridge · lower | 0 / 4 | 0 |
| Full ridge · previous | 0 / 4 | 0 |
| Gaussian 22 · lower | 0 / 4 | 0 |
| Gaussian 22 · previous | 0 / 4 | 0 |
| Gaussian 251 · lower | 0 / 4 | 0 |
| Gaussian 251 · previous | 0 / 4 | 0 |
| Mean · lower | 0 / 4 | 0 |
| Mean · previous | 0 / 4 | 0 |
| Median · lower | 0 / 4 | 0 |
| Median · previous | 0 / 4 | 0 |
| ParticleGAN 22 · lower | 0 / 4 | 0 |
| ParticleGAN 22 · previous | 0 / 4 | 0 |
| ParticleGAN 251 · lower | 0 / 4 | 0 |
| ParticleGAN 251 · previous | 0 / 4 | 0 |
| Reference ridge · lower | 0 / 4 | 0 |
| Reference ridge · previous | 0 / 4 | 0 |
| Uniform 22 · lower | 0 / 4 | 0 |
| Uniform 22 · previous | 0 / 4 | 0 |
| Uniform 251 · lower | 0 / 4 | 0 |
| Uniform 251 · previous | 0 / 4 | 0 |
| Without CellGemma 22 · lower | 0 / 4 | 0 |
| Without CellGemma 22 · previous | 0 / 4 | 0 |
| Without CellGemma 251 · lower | 0 / 4 | 0 |
| Without CellGemma 251 · previous | 0 / 4 | 0 |

### Alzheimer’s · changing what CellGemma sees

Both tau changes with preserved cell energy at 5 µM. A replay on the original compounds, holding out related drugs. This compares laboratory rankings only. [Source](research/treatment/current_v17/CONTEXT_PLAN.md) · [Registered lists](research/rounds/2026-12-19-cell-context/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| CellGemma prefix | 1 / 5 | 0 |
| Chemistry | 1 / 5 | 0 |
| Chemistry + RNA | 1 / 5 | 0 |
| New CellGemma · ParticleGAN | 1 / 5 | 0 |
| New CellGemma · measured | 1 / 5 | 0 |
| RNA | 1 / 5 | 0 |
| CellGemma generated | 0 / 5 | 0 |
| CellGemma measured | 0 / 5 | 0 |
| Combined with ParticleGAN | 0 / 5 | 0 |
| Combined with measured cells | 0 / 5 | 0 |
| Coverage | 0 / 5 | 0 |
| Disease reversal | 0 / 5 | 0 |
| New CellGemma · projected average | 0 / 5 | 0 |
| New tissue · ParticleGAN | 0 / 5 | 0 |
| New tissue · measured | 0 / 5 | 0 |
| New tissue · projected average | 0 / 5 | 0 |
| ParticleGAN reversal | 0 / 5 | 0 |
| Reversal + New CellGemma · ParticleGAN | 0 / 5 | 0 |
| Reversal + New CellGemma · measured | 0 / 5 | 0 |
| Reversal + New CellGemma · projected average | 0 / 5 | 0 |
| Three neighbors | 0 / 5 | 0 |
| Tissue + New CellGemma · ParticleGAN | 0 / 5 | 0 |
| Tissue + New CellGemma · measured | 0 / 5 | 0 |
| Tissue + New CellGemma · projected average | 0 / 5 | 0 |
| Training mean | 0 / 5 | 0 |

### Alzheimer’s · can tau and ATP guide an amyloid screen?

At 2 µM, at least 20% lower Aβ42, no increase in Aβ42/Aβ40 and at least 90% cell survival. No clinical result. Retrospective comparison. Five slots in each of four held groups of drug families. [Source](research/treatment/current_v17/AMYLOID_PLAN.md) · [Registered lists](research/rounds/2026-12-20-amyloid/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Five neighbors | 3 / 20 | 0 |
| Chemistry ridge | 2 / 20 | 0 |
| Tau and ATP margin | 2 / 20 | 0 |
| Three neighbors | 2 / 20 | 0 |
| Earlier network | 1 / 20 | 0 |
| Original best | 1 / 20 | 0 |
| ParticleGAN 22 | 1 / 20 | 0 |
| Random | 1 / 20 | 0 |
| Ridge | 1 / 20 | 0 |
| Tau only | 1 / 20 | 0 |
| no CellGemma / Random search | 1 / 20 | 0 |
| no generated | 1 / 20 | 0 |
| no generated / Ridge | 1 / 20 | 0 |
| no tau or ATP / ParticleGAN 251 | 1 / 20 | 0 |
| no tau or ATP / Ridge | 1 / 20 | 0 |
| ATP only | 0 / 20 | 0 |
| Example mean | 0 / 20 | 0 |
| Lab and chemistry | 0 / 20 | 0 |
| Local search | 0 / 20 | 0 |
| Other cell counts | 0 / 20 | 0 |
| ParticleGAN | 0 / 20 | 0 |
| ParticleGAN 251 | 0 / 20 | 0 |
| Random search | 0 / 20 | 0 |
| Survival neighbors | 0 / 20 | 0 |
| no CellGemma | 0 / 20 | 0 |
| no CellGemma / Example mean | 0 / 20 | 0 |
| no CellGemma / Local search | 0 / 20 | 0 |
| no CellGemma / Original best | 0 / 20 | 0 |
| no CellGemma / ParticleGAN 22 | 0 / 20 | 0 |
| no CellGemma / ParticleGAN 251 | 0 / 20 | 0 |
| no CellGemma / Ridge | 0 / 20 | 0 |
| no generated / Example mean | 0 / 20 | 0 |
| no generated / Local search | 0 / 20 | 0 |
| no generated / Original best | 0 / 20 | 0 |
| no generated / ParticleGAN 22 | 0 / 20 | 0 |
| no generated / ParticleGAN 251 | 0 / 20 | 0 |
| no generated / Random search | 0 / 20 | 0 |
| no tau or ATP | 0 / 20 | 0 |
| no tau or ATP / Example mean | 0 / 20 | 0 |
| no tau or ATP / Local search | 0 / 20 | 0 |
| no tau or ATP / Original best | 0 / 20 | 0 |
| no tau or ATP / ParticleGAN 22 | 0 / 20 | 0 |
| no tau or ATP / Random search | 0 / 20 | 0 |

### Alzheimer’s · all blood tests · GSE63060

A pass means an opposing gene change in all three people with a check on cell proportions at 1 µM. This cannot show treatment benefit. Ten choices from 121 drugs. Retrospective test. The two training studies use the same three blood donors for testing. [Source](research/treatment/current_v17/BLOOD_PLAN.md) · [Registered lists](research/rounds/2026-12-20-blood-all/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| All genes with CellGemma | 0 / 10 | 0 |
| Alphabetical | 0 / 10 | 0 |
| Compressed with CellGemma | 0 / 10 | 0 |
| Control cells with CellGemma | 0 / 10 | 0 |
| Control cells without blank correction | 0 / 10 | 0 |
| Earlier tissue with CellGemma | 0 / 10 | 0 |
| ParticleGAN with CellGemma | 0 / 10 | 0 |
| ParticleGAN without blank correction | 0 / 10 | 0 |
| Selected genes with CellGemma | 0 / 10 | 0 |

### Alzheimer’s · all blood tests · GSE63061

A pass means an opposing gene change in all three people with a check on cell proportions at 1 µM. This cannot show treatment benefit. Ten choices from 121 drugs. Retrospective test. The two training studies use the same three blood donors for testing. [Source](research/treatment/current_v17/BLOOD_PLAN.md) · [Registered lists](research/rounds/2026-12-20-blood-all-repeat/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| All genes with CellGemma | 0 / 10 | 0 |
| Alphabetical | 0 / 10 | 0 |
| Compressed with CellGemma | 0 / 10 | 0 |
| Control cells with CellGemma | 0 / 10 | 0 |
| Control cells without blank correction | 0 / 10 | 0 |
| Earlier tissue with CellGemma | 0 / 10 | 0 |
| ParticleGAN with CellGemma | 0 / 10 | 0 |
| ParticleGAN without blank correction | 0 / 10 | 0 |
| Selected genes with CellGemma | 0 / 10 | 0 |

### Alzheimer’s · two screens at similar amounts · GSE63060

A pass means an opposing gene change in all three people with a check on cell proportions at 1 µM. This cannot show treatment benefit. Ten choices from 107 drugs. Retrospective test. The two training studies use the same three blood donors for testing. [Source](research/treatment/current_v17/BLOOD_SECOND_PLAN.md) · [Registered lists](research/rounds/2026-12-20-blood-compare/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| All genes with CellGemma | 0 / 10 | 0 |
| Alphabetical | 0 / 10 | 0 |
| Average of starting finalists | 0 / 10 | 0 |
| Best single score in training | 0 / 10 | 0 |
| Best starting weights | 0 / 10 | 0 |
| Compressed with CellGemma | 0 / 10 | 0 |
| Control cells with CellGemma | 0 / 10 | 0 |
| Control cells without blank correction | 0 / 10 | 0 |
| Earlier tissue with CellGemma | 0 / 10 | 0 |
| Equal weights | 0 / 10 | 0 |
| LINCS with inferred genes, ParticleGAN | 0 / 10 | 0 |
| LINCS with inferred genes, all | 0 / 10 | 0 |
| LINCS with inferred genes, compressed | 0 / 10 | 0 |
| LINCS with inferred genes, selected | 0 / 10 | 0 |
| LINCS, ParticleGAN | 0 / 10 | 0 |
| LINCS, all | 0 / 10 | 0 |
| LINCS, compressed | 0 / 10 | 0 |
| LINCS, selected | 0 / 10 | 0 |
| Measured and CellGemma plus LINCS | 0 / 10 | 0 |
| Measured pair with inferred genes | 0 / 10 | 0 |
| ParticleGAN and CellGemma plus LINCS | 0 / 10 | 0 |
| ParticleGAN pair with inferred genes | 0 / 10 | 0 |
| ParticleGAN search, run 1 | 0 / 10 | 0 |
| ParticleGAN search, run 2 | 0 / 10 | 0 |
| ParticleGAN weight search | 0 / 10 | 0 |
| ParticleGAN with CellGemma | 0 / 10 | 0 |
| ParticleGAN without blank correction | 0 / 10 | 0 |
| Proposals only, run 1 | 0 / 10 | 0 |
| Proposals only, run 2 | 0 / 10 | 0 |
| Proposed weights only | 0 / 10 | 0 |
| Random search | 0 / 10 | 0 |
| Selected genes with CellGemma | 0 / 10 | 0 |
| Six inputs without generation | 0 / 10 | 0 |
| Small changes to finalists | 0 / 10 | 0 |

### Alzheimer’s · two screens at similar amounts · GSE63061

A pass means an opposing gene change in all three people with a check on cell proportions at 1 µM. This cannot show treatment benefit. Ten choices from 107 drugs. Retrospective test. The two training studies use the same three blood donors for testing. [Source](research/treatment/current_v17/BLOOD_SECOND_PLAN.md) · [Registered lists](research/rounds/2026-12-20-blood-compare-repeat/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| All genes with CellGemma | 0 / 10 | 0 |
| Alphabetical | 0 / 10 | 0 |
| Average of starting finalists | 0 / 10 | 0 |
| Best single score in training | 0 / 10 | 0 |
| Best starting weights | 0 / 10 | 0 |
| Compressed with CellGemma | 0 / 10 | 0 |
| Control cells with CellGemma | 0 / 10 | 0 |
| Control cells without blank correction | 0 / 10 | 0 |
| Earlier tissue with CellGemma | 0 / 10 | 0 |
| Equal weights | 0 / 10 | 0 |
| LINCS with inferred genes, ParticleGAN | 0 / 10 | 0 |
| LINCS with inferred genes, all | 0 / 10 | 0 |
| LINCS with inferred genes, compressed | 0 / 10 | 0 |
| LINCS with inferred genes, selected | 0 / 10 | 0 |
| LINCS, ParticleGAN | 0 / 10 | 0 |
| LINCS, all | 0 / 10 | 0 |
| LINCS, compressed | 0 / 10 | 0 |
| LINCS, selected | 0 / 10 | 0 |
| Measured and CellGemma plus LINCS | 0 / 10 | 0 |
| Measured pair with inferred genes | 0 / 10 | 0 |
| ParticleGAN and CellGemma plus LINCS | 0 / 10 | 0 |
| ParticleGAN pair with inferred genes | 0 / 10 | 0 |
| ParticleGAN search, run 1 | 0 / 10 | 0 |
| ParticleGAN search, run 2 | 0 / 10 | 0 |
| ParticleGAN weight search | 0 / 10 | 0 |
| ParticleGAN with CellGemma | 0 / 10 | 0 |
| ParticleGAN without blank correction | 0 / 10 | 0 |
| Proposals only, run 1 | 0 / 10 | 0 |
| Proposals only, run 2 | 0 / 10 | 0 |
| Proposed weights only | 0 / 10 | 0 |
| Random search | 0 / 10 | 0 |
| Selected genes with CellGemma | 0 / 10 | 0 |
| Six inputs without generation | 0 / 10 | 0 |
| Small changes to finalists | 0 / 10 | 0 |

### Alzheimer’s · two screens at the same amount · GSE63060

A pass means an opposing gene change in all three people with a check on cell proportions at 1 µM. This cannot show treatment benefit. Ten choices from 32 drugs. Retrospective test. The two training studies use the same three blood donors for testing. [Source](research/treatment/current_v17/BLOOD_SECOND_PLAN.md) · [Registered lists](research/rounds/2026-12-20-blood-exact/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| All genes with CellGemma | 0 / 10 | 0 |
| Alphabetical | 0 / 10 | 0 |
| Average of starting finalists | 0 / 10 | 0 |
| Best single score in training | 0 / 10 | 0 |
| Best starting weights | 0 / 10 | 0 |
| Compressed with CellGemma | 0 / 10 | 0 |
| Control cells with CellGemma | 0 / 10 | 0 |
| Control cells without blank correction | 0 / 10 | 0 |
| Earlier tissue with CellGemma | 0 / 10 | 0 |
| Equal weights | 0 / 10 | 0 |
| LINCS with inferred genes, ParticleGAN | 0 / 10 | 0 |
| LINCS with inferred genes, all | 0 / 10 | 0 |
| LINCS with inferred genes, compressed | 0 / 10 | 0 |
| LINCS with inferred genes, selected | 0 / 10 | 0 |
| LINCS, ParticleGAN | 0 / 10 | 0 |
| LINCS, all | 0 / 10 | 0 |
| LINCS, compressed | 0 / 10 | 0 |
| LINCS, selected | 0 / 10 | 0 |
| Measured and CellGemma plus LINCS | 0 / 10 | 0 |
| Measured pair with inferred genes | 0 / 10 | 0 |
| ParticleGAN and CellGemma plus LINCS | 0 / 10 | 0 |
| ParticleGAN pair with inferred genes | 0 / 10 | 0 |
| ParticleGAN search, run 1 | 0 / 10 | 0 |
| ParticleGAN search, run 2 | 0 / 10 | 0 |
| ParticleGAN weight search | 0 / 10 | 0 |
| ParticleGAN with CellGemma | 0 / 10 | 0 |
| ParticleGAN without blank correction | 0 / 10 | 0 |
| Proposals only, run 1 | 0 / 10 | 0 |
| Proposals only, run 2 | 0 / 10 | 0 |
| Proposed weights only | 0 / 10 | 0 |
| Random search | 0 / 10 | 0 |
| Selected genes with CellGemma | 0 / 10 | 0 |
| Six inputs without generation | 0 / 10 | 0 |
| Small changes to finalists | 0 / 10 | 0 |

### Alzheimer’s · two screens at the same amount · GSE63061

A pass means an opposing gene change in all three people with a check on cell proportions at 1 µM. This cannot show treatment benefit. Ten choices from 32 drugs. Retrospective test. The two training studies use the same three blood donors for testing. [Source](research/treatment/current_v17/BLOOD_SECOND_PLAN.md) · [Registered lists](research/rounds/2026-12-20-blood-exact-repeat/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| All genes with CellGemma | 0 / 10 | 0 |
| Alphabetical | 0 / 10 | 0 |
| Average of starting finalists | 0 / 10 | 0 |
| Best single score in training | 0 / 10 | 0 |
| Best starting weights | 0 / 10 | 0 |
| Compressed with CellGemma | 0 / 10 | 0 |
| Control cells with CellGemma | 0 / 10 | 0 |
| Control cells without blank correction | 0 / 10 | 0 |
| Earlier tissue with CellGemma | 0 / 10 | 0 |
| Equal weights | 0 / 10 | 0 |
| LINCS with inferred genes, ParticleGAN | 0 / 10 | 0 |
| LINCS with inferred genes, all | 0 / 10 | 0 |
| LINCS with inferred genes, compressed | 0 / 10 | 0 |
| LINCS with inferred genes, selected | 0 / 10 | 0 |
| LINCS, ParticleGAN | 0 / 10 | 0 |
| LINCS, all | 0 / 10 | 0 |
| LINCS, compressed | 0 / 10 | 0 |
| LINCS, selected | 0 / 10 | 0 |
| Measured and CellGemma plus LINCS | 0 / 10 | 0 |
| Measured pair with inferred genes | 0 / 10 | 0 |
| ParticleGAN and CellGemma plus LINCS | 0 / 10 | 0 |
| ParticleGAN pair with inferred genes | 0 / 10 | 0 |
| ParticleGAN search, run 1 | 0 / 10 | 0 |
| ParticleGAN search, run 2 | 0 / 10 | 0 |
| ParticleGAN weight search | 0 / 10 | 0 |
| ParticleGAN with CellGemma | 0 / 10 | 0 |
| ParticleGAN without blank correction | 0 / 10 | 0 |
| Proposals only, run 1 | 0 / 10 | 0 |
| Proposals only, run 2 | 0 / 10 | 0 |
| Proposed weights only | 0 / 10 | 0 |
| Random search | 0 / 10 | 0 |
| Selected genes with CellGemma | 0 / 10 | 0 |
| Six inputs without generation | 0 / 10 | 0 |
| Small changes to finalists | 0 / 10 | 0 |

### Alzheimer’s · which tests need a closer look?

A pass here means we correctly flagged low ATP at either reading. It is a laboratory warning. Historical check. Five choices per held group of drug families. Finding a warning does not count as a treatment success. [Source](research/treatment/current_v17/WARNING_PLAN.md) · [Registered lists](research/rounds/2026-12-20-cell-warnings/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Count at 3.33 | 11 / 20 | 0 |
| Average of 6 lab scores | 8 / 20 | 0 |
| Count at 10 | 8 / 20 | 0 |
| Lab and chemistry | 8 / 20 | 0 |
| Average of 16 | 7 / 20 | 0 |
| Chemistry ridge | 7 / 20 | 0 |
| Image change | 7 / 20 | 0 |
| RNA ridge | 7 / 20 | 0 |
| Random search | 7 / 20 | 0 |
| Image agreement | 6 / 20 | 0 |
| Local search | 6 / 20 | 0 |
| Original best | 6 / 20 | 0 |
| CellGemma reference ridge | 5 / 20 | 0 |
| Chemistry only | 5 / 20 | 0 |
| All inputs ridge | 4 / 20 | 0 |
| Chemistry neighbors | 4 / 20 | 0 |
| ParticleGAN | 4 / 20 | 0 |
| ParticleGAN 22 | 4 / 20 | 0 |
| Availability only | 3 / 20 | 0 |
| CellGemma generated length | 3 / 20 | 0 |
| CellGemma measured length | 3 / 20 | 0 |
| CellGemma projected length | 3 / 20 | 0 |
| CellGemma reference length | 3 / 20 | 0 |
| No generated profile | 3 / 20 | 0 |
| ParticleGAN 251 | 3 / 20 | 0 |
| Random order | 3 / 20 | 0 |
| CellGemma measured ridge | 2 / 20 | 0 |
| CellGemma projected ridge | 2 / 20 | 0 |
| Example mean | 2 / 20 | 0 |
| Image ridge | 2 / 20 | 0 |
| Shuffled training | 2 / 20 | 0 |
| Simulated and chemistry | 2 / 20 | 0 |
| CellGemma generated ridge | 1 / 20 | 0 |

### Predicting separate control results

Thioflavin T inhibition and inactive optical control. An unresolved result is never counted as a pass. Known outcomes, four held groups of families. Five choices each. [Source](research/treatment/current_v17/COMPONENT_PLAN.md) · [Registered lists](research/rounds/2026-12-20-components/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Full models only / Example mean | 14 / 20 | 6 |
| Full models only / Fresh | 13 / 20 | 7 |
| Full models only / Local | 13 / 20 | 7 |
| Full models only / ParticleGAN | 13 / 20 | 7 |
| Full models only / ParticleGAN 22 | 13 / 20 | 7 |
| Full models only / ParticleGAN 251 | 13 / 20 | 7 |
| Full models only / Starting winner | 13 / 20 | 7 |
| Combined only / Example mean | 12 / 20 | 7 |
| Combined only / Forced ParticleGAN | 12 / 20 | 7 |
| Forced ParticleGAN | 12 / 20 | 8 |
| Full models only / Forced ParticleGAN | 12 / 20 | 8 |
| Joint First forest | 12 / 20 | 7 |
| Joint Full forest | 12 / 20 | 7 |
| Centered / Example mean | 11 / 20 | 9 |
| Centered / Forced ParticleGAN | 11 / 20 | 9 |
| Centered / Fresh | 11 / 20 | 9 |
| Centered / Local | 11 / 20 | 9 |
| Centered / ParticleGAN | 11 / 20 | 9 |
| Centered / ParticleGAN 22 | 11 / 20 | 8 |
| Centered / Starting winner | 11 / 20 | 8 |
| Combined only / Local | 11 / 20 | 7 |
| Equal vote | 11 / 20 | 8 |
| Example mean | 11 / 20 | 9 |
| First logistic | 11 / 20 | 6 |
| Fresh | 11 / 20 | 9 |
| Joint Full logistic | 11 / 20 | 8 |
| Local | 11 / 20 | 9 |
| Minimum Full forest | 11 / 20 | 7 |
| Original inputs / Local | 11 / 20 | 9 |
| ParticleGAN | 11 / 20 | 9 |
| ParticleGAN 22 | 11 / 20 | 9 |
| ParticleGAN 251 | 11 / 20 | 8 |
| Product Full forest | 11 / 20 | 9 |
| Separate only / Example mean | 11 / 20 | 8 |
| Separate only / Local | 11 / 20 | 7 |
| Starting winner | 11 / 20 | 8 |
| Average Full logistic | 10 / 20 | 10 |
| Centered / ParticleGAN 251 | 10 / 20 | 10 |
| Combined only / ParticleGAN | 10 / 20 | 9 |
| Combined only / ParticleGAN 251 | 10 / 20 | 9 |
| Combined only / Starting winner | 10 / 20 | 8 |
| Forest | 10 / 20 | 9 |
| Full logistic | 10 / 20 | 10 |
| Full ridge | 10 / 20 | 10 |
| Minimum Full logistic | 10 / 20 | 9 |
| Original inputs / ParticleGAN 251 | 10 / 20 | 9 |
| Product Full logistic | 10 / 20 | 10 |
| Separate only / Forced ParticleGAN | 10 / 20 | 9 |
| Separate only / ParticleGAN | 10 / 20 | 8 |
| Separate only / ParticleGAN 22 | 10 / 20 | 8 |
| Separate only / ParticleGAN 251 | 10 / 20 | 8 |
| Stack forest | 10 / 20 | 10 |
| Stack logistic | 10 / 20 | 9 |
| Combined only / Fresh | 9 / 20 | 9 |
| Combined only / ParticleGAN 22 | 9 / 20 | 9 |
| Earlier ParticleGAN | 9 / 20 | 9 |
| Joint First boosting | 9 / 20 | 9 |
| Original inputs / Example mean | 9 / 20 | 9 |
| Original inputs / Forced ParticleGAN | 9 / 20 | 10 |
| Original inputs / Fresh | 9 / 20 | 9 |
| Original inputs / ParticleGAN | 9 / 20 | 10 |
| Original inputs / ParticleGAN 22 | 9 / 20 | 9 |
| Original inputs / Starting winner | 9 / 20 | 9 |
| Product consensus | 9 / 20 | 10 |
| Separate only / Fresh | 9 / 20 | 9 |
| Separate only / Starting winner | 9 / 20 | 9 |
| Stack ridge | 9 / 20 | 9 |
| Average First boosting | 8 / 20 | 11 |
| Average First forest | 8 / 20 | 10 |
| Minimum First forest | 8 / 20 | 8 |
| Product First boosting | 8 / 20 | 10 |
| Product First forest | 8 / 20 | 9 |
| Average Full forest | 7 / 20 | 13 |
| Minimum First boosting | 7 / 20 | 11 |
| Minimum First logistic | 7 / 20 | 12 |
| Shuffled / Fresh | 5 / 20 | 9 |
| Shuffled / ParticleGAN 251 | 5 / 20 | 9 |
| Shuffled / Starting winner | 5 / 20 | 9 |
| Average First logistic | 4 / 20 | 13 |
| Joint First logistic | 4 / 20 | 14 |
| Product First logistic | 4 / 20 | 13 |
| Shuffled / Local | 4 / 20 | 10 |
| Shuffled / ParticleGAN | 4 / 20 | 10 |
| Shuffled / ParticleGAN 22 | 4 / 20 | 11 |
| Shuffled / Example mean | 2 / 20 | 5 |
| Deposited score | 1 / 20 | 7 |
| Readable | 1 / 20 | 11 |
| Shuffled / Forced ParticleGAN | 0 / 20 | 9 |

### Alzheimer’s · should we keep the first rule?

A hit identifies low ATP at either reading. It is a laboratory warning. Retrospective check of training choices. Five places per held group of chemical families, 20 in total. [Source](research/treatment/current_v17/CONTROLLER_PLAN.md) · [Registered lists](research/rounds/2026-12-20-controllers/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Reading / Count at 3.33 | 11 / 20 | 0 |
| Warning / Count at 3.33 | 11 / 20 | 0 |
| Reading / Original best | 8 / 20 | 0 |
| Reading / Local search 22 | 7 / 20 | 0 |
| Reading / Local search with retention | 7 / 20 | 0 |
| Reading / Local search with retention 22 | 7 / 20 | 0 |
| Reading / Local search with retention 251 | 7 / 20 | 0 |
| Reading / ParticleGAN with retention | 7 / 20 | 0 |
| Reading / ParticleGAN with retention 22 | 7 / 20 | 0 |
| Reading / ParticleGAN with retention 251 | 7 / 20 | 0 |
| Reading / Random search with retention | 7 / 20 | 0 |
| Reading / Random search with retention 22 | 7 / 20 | 0 |
| Warning / Input mean | 7 / 20 | 0 |
| Warning / Random search | 7 / 20 | 0 |
| Reading / Random search with retention 251 | 6 / 20 | 0 |
| Warning / Local search | 6 / 20 | 0 |
| Warning / Local search with retention 251 | 6 / 20 | 0 |
| Warning / Original best | 6 / 20 | 0 |
| Warning / ParticleGAN with retention | 6 / 20 | 0 |
| Warning / ParticleGAN with retention 22 | 6 / 20 | 0 |
| Warning / Random search with retention 251 | 6 / 20 | 0 |
| Reading / Local search | 5 / 20 | 0 |
| Reading / ParticleGAN 251 | 5 / 20 | 0 |
| Reading / Ridge | 5 / 20 | 0 |
| Warning / Local search with retention | 5 / 20 | 0 |
| Warning / ParticleGAN with retention 251 | 5 / 20 | 0 |
| Reading / Local search 251 | 4 / 20 | 0 |
| Reading / ParticleGAN 22 | 4 / 20 | 0 |
| Warning / ParticleGAN | 4 / 20 | 0 |
| Warning / ParticleGAN 22 | 4 / 20 | 0 |
| Warning / Proposal mean | 4 / 20 | 0 |
| Warning / Random search with retention | 4 / 20 | 0 |
| Warning / Random search with retention 22 | 4 / 20 | 0 |
| Warning / Ridge | 4 / 20 | 0 |
| Reading / Example mean | 3 / 20 | 0 |
| Reading / Input mean | 3 / 20 | 0 |
| Reading / ParticleGAN | 3 / 20 | 0 |
| Reading / Proposal mean | 3 / 20 | 0 |
| Reading / Random search 22 | 3 / 20 | 0 |
| Reading / Random search 251 | 3 / 20 | 0 |
| Warning / Local search 22 | 3 / 20 | 0 |
| Warning / Local search 251 | 3 / 20 | 0 |
| Warning / Local search with retention 22 | 3 / 20 | 0 |
| Warning / ParticleGAN 251 | 3 / 20 | 0 |
| Warning / Random search 22 | 3 / 20 | 0 |
| Warning / Random search 251 | 3 / 20 | 0 |
| Warning / Example mean | 2 / 20 | 0 |
| Warning / Negative mean | 2 / 20 | 0 |
| Reading / Random search | 1 / 20 | 0 |
| Reading / Negative mean | 0 / 20 | 0 |

### Daily abilities · molecule ranking

Nominal superiority in daily abilities. A test of ranking only. Larger effects, harms and replication are separate. Retrospective. One selected placebo comparison per parent. Includes previously reviewed trials and secondary measures. [Source](research/treatment/current_v17/EVERYDAY_PLAN.md) · [Registered lists](research/rounds/2026-12-20-everyday-structure/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| CellGemma tissue · ParticleGAN | 1 / 4 | 0 |
| CellGemma tissue · compressed | 1 / 4 | 0 |
| CellGemma tissue · measured | 1 / 4 | 1 |
| Number of drugs | 1 / 4 | 0 |
| Other indications | 1 / 4 | 1 |
| Study size | 1 / 4 | 0 |
| Alphabetical | 0 / 4 | 2 |
| CellGemma blood 63060 · ParticleGAN | 0 / 4 | 2 |
| CellGemma blood 63060 · complete | 0 / 4 | 0 |
| CellGemma blood 63060 · compressed | 0 / 4 | 1 |
| CellGemma blood 63060 · measured | 0 / 4 | 0 |
| CellGemma blood 63061 · ParticleGAN | 0 / 4 | 0 |
| CellGemma blood 63061 · complete | 0 / 4 | 3 |
| CellGemma blood 63061 · compressed | 0 / 4 | 3 |
| CellGemma blood 63061 · measured | 0 / 4 | 3 |
| CellGemma tissue and blood · ParticleGAN | 0 / 4 | 1 |
| CellGemma tissue and blood · compressed | 0 / 4 | 1 |
| CellGemma tissue and blood · measured | 0 / 4 | 1 |
| CellGemma tissue difference · ParticleGAN | 0 / 4 | 0 |
| CellGemma tissue difference · compressed | 0 / 4 | 0 |
| CellGemma tissue difference · measured | 0 / 4 | 2 |
| Compressed target | 0 / 4 | 1 |
| Measured target | 0 / 4 | 1 |
| ParticleGAN target | 0 / 4 | 1 |
| Reference target activity | 0 / 4 | 2 |

### Daily abilities · target ranking

Nominal superiority in daily abilities. A test of ranking only. Larger effects, harms and replication are separate. Retrospective. One selected placebo comparison per parent. Includes previously reviewed trials and secondary measures. [Source](research/treatment/current_v17/EVERYDAY_PLAN.md) · [Registered lists](research/rounds/2026-12-20-everyday-target/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Compressed target | 1 / 4 | 0 |
| Measured target | 1 / 4 | 0 |
| Number of drugs | 1 / 4 | 2 |
| ParticleGAN target | 1 / 4 | 0 |
| Study size | 1 / 4 | 0 |
| Alphabetical | 0 / 4 | 3 |
| Other indications | 0 / 4 | 2 |
| Reference target activity | 0 / 4 | 1 |

### Alzheimer’s · a second tau and energy reading

Alzheimer’s · a second tau and energy reading in a historical screen. Laboratory measurements only. Earlier measurement given to the method. Keep related drugs in the same held group. Five choices per group. [Source](research/treatment/current_v17/FIRST_PLAN.md) · [Registered lists](research/rounds/2026-12-20-first/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| First only / Local | 13 / 20 | 0 |
| First only / Fresh | 11 / 20 | 0 |
| First regression | 11 / 20 | 0 |
| Similar first hits | 11 / 20 | 0 |
| Similar first values | 11 / 20 | 0 |
| Without CellGemma / Fresh | 11 / 20 | 0 |
| Without CellGemma / Local | 11 / 20 | 0 |
| Without CellGemma / ParticleGAN 22 | 11 / 20 | 0 |
| Without CellGemma / Starting winner | 11 / 20 | 0 |
| Example mean | 10 / 20 | 0 |
| First only / Example mean | 10 / 20 | 0 |
| First only / Forced ParticleGAN | 10 / 20 | 0 |
| First only / ParticleGAN | 10 / 20 | 0 |
| First only / ParticleGAN 22 | 10 / 20 | 0 |
| First only / ParticleGAN 251 | 10 / 20 | 0 |
| First only / Starting winner | 10 / 20 | 0 |
| Fresh | 10 / 20 | 0 |
| Local | 10 / 20 | 0 |
| ParticleGAN | 10 / 20 | 0 |
| ParticleGAN 22 | 10 / 20 | 0 |
| ParticleGAN 251 | 10 / 20 | 0 |
| Starting winner | 10 / 20 | 0 |
| Without CellGemma / ParticleGAN | 10 / 20 | 0 |
| Without CellGemma / ParticleGAN 251 | 10 / 20 | 0 |
| Without generated / Fresh | 10 / 20 | 0 |
| Without generated / Local | 10 / 20 | 0 |
| Without generated / ParticleGAN | 10 / 20 | 0 |
| Without generated / ParticleGAN 22 | 10 / 20 | 0 |
| Without generated / ParticleGAN 251 | 10 / 20 | 0 |
| Without generated / Starting winner | 10 / 20 | 0 |
| First score | 9 / 20 | 0 |
| Forced ParticleGAN | 9 / 20 | 0 |
| Without CellGemma / Forced ParticleGAN | 9 / 20 | 0 |
| Without generated / Forced ParticleGAN | 9 / 20 | 0 |
| Ridge | 8 / 20 | 0 |
| Without CellGemma / Example mean | 8 / 20 | 0 |
| Without generated / Example mean | 8 / 20 | 0 |
| Full regression | 7 / 20 | 0 |
| Equal vote | 4 / 20 | 0 |
| First detail A | 4 / 20 | 0 |
| Count at 3.33 | 3 / 20 | 0 |
| Without first / ParticleGAN 22 | 3 / 20 | 0 |
| Chemistry ridge | 2 / 20 | 0 |
| Count at 10 | 2 / 20 | 0 |
| Without first / Forced ParticleGAN | 2 / 20 | 0 |
| Without first / Local | 2 / 20 | 0 |
| Without first / ParticleGAN | 2 / 20 | 0 |
| CellGemma measured ridge | 1 / 20 | 0 |
| CellGemma reference ridge | 1 / 20 | 0 |
| Chemistry neighbors | 1 / 20 | 0 |
| RNA ridge | 1 / 20 | 0 |
| Without first / Fresh | 1 / 20 | 0 |
| Without first / ParticleGAN 251 | 1 / 20 | 0 |
| Without first / Starting winner | 1 / 20 | 0 |
| CellGemma generated ridge | 0 / 20 | 0 |
| CellGemma projected ridge | 0 / 20 | 0 |
| First detail B | 0 / 20 | 0 |
| Image ridge | 0 / 20 | 0 |
| Without first / Example mean | 0 / 20 | 0 |

### Learning from the strongest proposals

Thioflavin T inhibition and inactive optical control. A missing result does not count as a pass. Known results. Five picks in each of four groups of held chemical families. [Source](research/treatment/current_v17/ITERATION_PLAN.md) · [Registered lists](research/rounds/2026-12-20-iteration/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Covariance round 1 | 12 / 20 | 8 |
| Covariance round 2 | 12 / 20 | 8 |
| Joint First forest | 12 / 20 | 7 |
| Joint Full forest | 12 / 20 | 7 |
| Local | 12 / 20 | 8 |
| Local round 2 | 12 / 20 | 8 |
| Local round 3 | 12 / 20 | 8 |
| Covariance | 11 / 20 | 9 |
| Covariance round 3 | 11 / 20 | 9 |
| Equal vote | 11 / 20 | 8 |
| Example mean | 11 / 20 | 9 |
| First logistic | 11 / 20 | 6 |
| Fixed examples | 11 / 20 | 9 |
| Fixed examples round 1 | 11 / 20 | 9 |
| Fixed examples round 2 | 11 / 20 | 9 |
| Fixed examples round 3 | 11 / 20 | 9 |
| Fresh | 11 / 20 | 9 |
| Fresh round 1 | 11 / 20 | 9 |
| Fresh round 2 | 11 / 20 | 9 |
| Joint Full logistic | 11 / 20 | 8 |
| Local round 1 | 11 / 20 | 9 |
| Minimum Full forest | 11 / 20 | 7 |
| ParticleGAN | 11 / 20 | 9 |
| ParticleGAN 22 | 11 / 20 | 9 |
| ParticleGAN 251 | 11 / 20 | 9 |
| Previous component search | 11 / 20 | 9 |
| Product Full forest | 11 / 20 | 9 |
| Round 1 | 11 / 20 | 9 |
| Round 2 | 11 / 20 | 9 |
| Round 3 | 11 / 20 | 9 |
| Starting winner | 11 / 20 | 8 |
| Average Full logistic | 10 / 20 | 10 |
| Forest | 10 / 20 | 9 |
| Fresh round 3 | 10 / 20 | 10 |
| Full logistic | 10 / 20 | 10 |
| Full ridge | 10 / 20 | 10 |
| Minimum Full logistic | 10 / 20 | 9 |
| Product Full logistic | 10 / 20 | 10 |
| Stack forest | 10 / 20 | 10 |
| Stack logistic | 10 / 20 | 9 |
| Earlier ParticleGAN | 9 / 20 | 9 |
| Joint First boosting | 9 / 20 | 9 |
| Product consensus | 9 / 20 | 10 |
| Stack ridge | 9 / 20 | 9 |
| Average First boosting | 8 / 20 | 11 |
| Average First forest | 8 / 20 | 10 |
| Minimum First forest | 8 / 20 | 8 |
| Product First boosting | 8 / 20 | 10 |
| Product First forest | 8 / 20 | 9 |
| Average Full forest | 7 / 20 | 13 |
| Minimum First boosting | 7 / 20 | 11 |
| Minimum First logistic | 7 / 20 | 12 |
| Average First logistic | 4 / 20 | 13 |
| Joint First logistic | 4 / 20 | 14 |
| Product First logistic | 4 / 20 | 13 |
| Shuffled | 4 / 20 | 9 |
| Deposited score | 1 / 20 | 7 |
| Readable | 1 / 20 | 11 |

### Additional placebo comparisons · CellGemma and molecule

Favorable estimate on one specified primary measure with a two-sided P below 0.05 or a 95% interval excluding no effect. Historical trial lookup. First matching dose, largest additional trial per parent. Distinct clinical outcomes. This does not establish safety or benefit for an individual. [Source](research/treatment/current_v17/MULTI_PLAN.md) · [Registered lists](research/rounds/2026-12-20-more-molecule/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| CellGemma reversal with Compressed change | 1 / 4 | 0 |
| CellGemma reversal with Measured change | 1 / 4 | 0 |
| CellGemma reversal with ParticleGAN v21 | 1 / 4 | 0 |
| Number of drugs | 1 / 4 | 0 |
| CellGemma change with Compressed change | 0 / 4 | 1 |
| CellGemma change with Measured change | 0 / 4 | 1 |
| CellGemma change with ParticleGAN v21 | 0 / 4 | 1 |
| Compressed change | 0 / 4 | 1 |
| Enrollment | 0 / 4 | 0 |
| Joint v17 | 0 / 4 | 1 |
| Measured change | 0 / 4 | 1 |
| Other indications | 0 / 4 | 3 |
| ParticleGAN v21 | 0 / 4 | 2 |
| Reference abundance | 0 / 4 | 2 |
| Separate v17 | 0 / 4 | 2 |

### Additional placebo comparisons · mapped targets

Favorable estimate on one specified primary measure with a two-sided P below 0.05 or a 95% interval excluding no effect. Historical trial lookup. First matching dose, largest additional trial per parent. Distinct clinical outcomes. This does not establish safety or benefit for an individual. [Source](research/treatment/current_v17/MULTI_PLAN.md) · [Registered lists](research/rounds/2026-12-20-more-target/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Number of drugs | 1 / 5 | 0 |
| Compressed change | 0 / 5 | 2 |
| Enrollment | 0 / 5 | 0 |
| Joint v17 | 0 / 5 | 2 |
| Measured change | 0 / 5 | 1 |
| Other indications | 0 / 5 | 3 |
| ParticleGAN v21 | 0 / 5 | 2 |
| Reference abundance | 0 / 5 | 2 |
| Separate v17 | 0 / 5 | 2 |

### Alzheimer’s · flag a lower viable cell count

Warning from microscopy at 10 µM after 48 hours. Retrospective. A hit means a warning. Five slots among 77 neural cell tests. Related molecules were excluded from each fit. The counts and lost wells rules also use measurements after exposure. [Source](research/treatment/current_v17/NEURAL_PLAN.md) · [Registered lists](research/rounds/2026-12-20-neural-counts/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Counts · 10 µM | 4 / 5 | 0 |
| Counts · 1 µM | 3 / 5 | 0 |
| Lost RNA wells | 3 / 5 | 0 |
| Measured · 1 µM | 1 / 5 | 0 |
| Measured · Change | 1 / 5 | 0 |
| ParticleGAN · 1 µM | 1 / 5 | 0 |
| ParticleGAN · Change | 1 / 5 | 0 |
| Projected · 1 µM | 1 / 5 | 0 |
| Projected · 10 µM | 1 / 5 | 0 |
| Projected · Change | 1 / 5 | 0 |
| Three neighbors | 1 / 5 | 0 |
| Chemistry | 0 / 5 | 0 |
| Measured · 10 µM | 0 / 5 | 0 |
| ParticleGAN · 10 µM | 0 / 5 | 0 |
| Plate | 0 / 5 | 0 |
| Prefix · 1 µM | 0 / 5 | 0 |
| Prefix · 10 µM | 0 / 5 | 0 |
| Prefix · Change | 0 / 5 | 0 |
| Reference · 1 µM | 0 / 5 | 0 |
| Reference · 10 µM | 0 / 5 | 0 |
| Reference · Change | 0 / 5 | 0 |

### Low cell activity · paired ParticleGAN

Low cell activity in the earlier screen. No patient outcomes. Predict two lab measurements. Hold out chemical families and select five per group. [Source](research/treatment/current_v17/PAIRED_PLAN.md) · [Registered lists](research/rounds/2026-12-20-paired/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Input Count at 3.33 | 11 / 20 | 0 |
| Full lab average | 9 / 20 | 0 |
| No generated state | 9 / 20 | 0 |
| No generated state 251 | 9 / 20 | 0 |
| Input Count at 10 | 8 / 20 | 0 |
| Lab average | 8 / 20 | 0 |
| No CellGemma at 100 | 8 / 20 | 0 |
| Standalone E22 at 100 | 8 / 20 | 0 |
| Input Image change | 7 / 20 | 0 |
| No generated state at 100 | 7 / 20 | 0 |
| ParticleGAN E22 251 | 7 / 20 | 0 |
| ParticleGAN E22 at 100 | 7 / 20 | 0 |
| ParticleGAN v21 search | 7 / 20 | 0 |
| Squared error | 7 / 20 | 0 |
| Standalone E22 | 7 / 20 | 0 |
| Input Image agreement | 6 / 20 | 0 |
| No generated state 22 | 6 / 20 | 0 |
| ParticleGAN E22 | 6 / 20 | 0 |
| ParticleGAN E22 22 | 6 / 20 | 0 |
| Ridge | 6 / 20 | 0 |
| Single ridge | 6 / 20 | 0 |
| Squared error 22 | 6 / 20 | 0 |
| Squared error 251 | 6 / 20 | 0 |
| Squared error at 100 | 6 / 20 | 0 |
| Standalone E22 251 | 6 / 20 | 0 |
| Full single ridge | 5 / 20 | 0 |
| Input CellGemma reference ridge | 5 / 20 | 0 |
| No CellGemma | 5 / 20 | 0 |
| No CellGemma 22 | 5 / 20 | 0 |
| No CellGemma 251 | 5 / 20 | 0 |
| Ridge with guard | 5 / 20 | 0 |
| Standalone E22 22 | 5 / 20 | 0 |
| Input CellGemma generated ridge | 4 / 20 | 0 |
| Input Chemistry neighbors | 4 / 20 | 0 |
| Input Chemistry ridge | 4 / 20 | 0 |
| Input CellGemma generated length | 3 / 20 | 0 |
| Input CellGemma measured length | 3 / 20 | 0 |
| Input CellGemma measured ridge | 3 / 20 | 0 |
| Input CellGemma projected length | 3 / 20 | 0 |
| Input CellGemma projected ridge | 3 / 20 | 0 |
| Input CellGemma reference length | 3 / 20 | 0 |
| Input Image ridge | 3 / 20 | 0 |
| Input RNA ridge | 3 / 20 | 0 |
| Mean | 1 / 20 | 0 |

### Lower tau ratio and preserved ATP · paired ParticleGAN

Lower tau ratio and preserved ATP in the earlier screen. No patient outcomes. Predict two lab measurements. Hold out chemical families and select five per group. [Source](research/treatment/current_v17/PAIRED_PLAN.md) · [Registered lists](research/rounds/2026-12-20-paired-signals/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| No CellGemma | 1 / 20 | 0 |
| No CellGemma 22 | 1 / 20 | 0 |
| No CellGemma 251 | 1 / 20 | 0 |
| No CellGemma at 100 | 1 / 20 | 0 |
| No generated state at 100 | 1 / 20 | 0 |
| ParticleGAN E22 at 100 | 1 / 20 | 0 |
| Ridge | 1 / 20 | 0 |
| Ridge with guard | 1 / 20 | 0 |
| Squared error | 1 / 20 | 0 |
| Squared error 22 | 1 / 20 | 0 |
| Squared error 251 | 1 / 20 | 0 |
| Squared error at 100 | 1 / 20 | 0 |
| Standalone E22 251 | 1 / 20 | 0 |
| Standalone E22 at 100 | 1 / 20 | 0 |
| Lab average | 0 / 20 | 0 |
| Mean | 0 / 20 | 0 |
| No generated state | 0 / 20 | 0 |
| No generated state 22 | 0 / 20 | 0 |
| No generated state 251 | 0 / 20 | 0 |
| ParticleGAN E22 | 0 / 20 | 0 |
| ParticleGAN E22 22 | 0 / 20 | 0 |
| ParticleGAN E22 251 | 0 / 20 | 0 |
| ParticleGAN v21 search | 0 / 20 | 0 |
| Single ridge | 0 / 20 | 0 |
| Standalone E22 | 0 / 20 | 0 |
| Standalone E22 22 | 0 / 20 | 0 |

### Checking a local numerical repair

Thioflavin T inhibition and inactive optical control. The incomplete primary fits remain in the first comparison. The previous reference rows are repeated for comparison. This diagnostic adds no measurements. [Source](research/treatment/current_v17/PRECISION_PLAN.md) · [Registered lists](research/rounds/2026-12-20-precision/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Covariance round 1 | 12 / 20 | 8 |
| Covariance round 2 | 12 / 20 | 8 |
| Joint First forest | 12 / 20 | 7 |
| Joint Full forest | 12 / 20 | 7 |
| Local | 12 / 20 | 8 |
| Local round 2 | 12 / 20 | 8 |
| Local round 3 | 12 / 20 | 8 |
| Covariance | 11 / 20 | 9 |
| Covariance round 3 | 11 / 20 | 9 |
| Equal vote | 11 / 20 | 8 |
| Example mean | 11 / 20 | 9 |
| First logistic | 11 / 20 | 6 |
| Fixed examples | 11 / 20 | 9 |
| Fixed examples round 1 | 11 / 20 | 9 |
| Fixed examples round 2 | 11 / 20 | 9 |
| Fixed examples round 3 | 11 / 20 | 9 |
| Fresh | 11 / 20 | 9 |
| Fresh round 1 | 11 / 20 | 9 |
| Fresh round 2 | 11 / 20 | 9 |
| Joint Full logistic | 11 / 20 | 8 |
| Local round 1 | 11 / 20 | 9 |
| Minimum Full forest | 11 / 20 | 7 |
| ParticleGAN | 11 / 20 | 9 |
| ParticleGAN 22 | 11 / 20 | 9 |
| ParticleGAN 251 | 11 / 20 | 9 |
| Precision fixed examples | 11 / 20 | 9 |
| Precision repair | 11 / 20 | 9 |
| Precision repair 22 | 11 / 20 | 9 |
| Precision repair 251 | 11 / 20 | 9 |
| Precision round 1 | 11 / 20 | 9 |
| Precision round 2 | 11 / 20 | 9 |
| Precision round 3 | 11 / 20 | 9 |
| Previous component search | 11 / 20 | 9 |
| Product Full forest | 11 / 20 | 9 |
| Round 1 | 11 / 20 | 9 |
| Round 2 | 11 / 20 | 9 |
| Round 3 | 11 / 20 | 9 |
| Starting winner | 11 / 20 | 8 |
| Average Full logistic | 10 / 20 | 10 |
| Forest | 10 / 20 | 9 |
| Fresh round 3 | 10 / 20 | 10 |
| Full logistic | 10 / 20 | 10 |
| Full ridge | 10 / 20 | 10 |
| Minimum Full logistic | 10 / 20 | 9 |
| Product Full logistic | 10 / 20 | 10 |
| Stack forest | 10 / 20 | 10 |
| Stack logistic | 10 / 20 | 9 |
| Earlier ParticleGAN | 9 / 20 | 9 |
| Joint First boosting | 9 / 20 | 9 |
| Product consensus | 9 / 20 | 10 |
| Stack ridge | 9 / 20 | 9 |
| Average First boosting | 8 / 20 | 11 |
| Average First forest | 8 / 20 | 10 |
| Minimum First forest | 8 / 20 | 8 |
| Product First boosting | 8 / 20 | 10 |
| Product First forest | 8 / 20 | 9 |
| Average Full forest | 7 / 20 | 13 |
| Minimum First boosting | 7 / 20 | 11 |
| Minimum First logistic | 7 / 20 | 12 |
| Average First logistic | 4 / 20 | 13 |
| Joint First logistic | 4 / 20 | 14 |
| Precision shuffled | 4 / 20 | 9 |
| Product First logistic | 4 / 20 | 13 |
| Shuffled | 4 / 20 | 9 |
| Deposited score | 1 / 20 | 7 |
| Readable | 1 / 20 | 11 |

### Matched laboratory retests · Thioflavin T inhibition and inactive optical control

Thioflavin T inhibition and inactive optical control. Inconclusive stays unknown. Five per held group. Families are held out together. [Source](research/treatment/current_v17/RECHECK_FIT_PLAN.md) · [Registered lists](research/rounds/2026-12-20-recheck/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Published tokenizer / ParticleGAN 22 | 13 / 20 | 7 |
| Morgan neighbors | 12 / 20 | 6 |
| Pairs / Forced ParticleGAN | 12 / 20 | 8 |
| Pairs / ParticleGAN 22 | 12 / 20 | 8 |
| Scaled ChemBERTa | 12 / 20 | 5 |
| Scaled Morgan neighbors | 12 / 20 | 6 |
| ChemBERTa | 11 / 20 | 6 |
| First logistic | 11 / 20 | 6 |
| Forced ParticleGAN | 11 / 20 | 9 |
| MACCS ridge | 11 / 20 | 9 |
| Morgan ridge | 11 / 20 | 9 |
| Pairs / Fresh | 11 / 20 | 9 |
| Pairs / Local | 11 / 20 | 9 |
| Pairs / ParticleGAN | 11 / 20 | 9 |
| Pairs / ParticleGAN 251 | 11 / 20 | 9 |
| Pairs / Starting winner | 11 / 20 | 9 |
| Published tokenizer / Forced ParticleGAN | 11 / 20 | 9 |
| Published tokenizer / ParticleGAN | 11 / 20 | 9 |
| Published tokenizer / ParticleGAN 251 | 11 / 20 | 9 |
| Scaled MACCS ridge | 11 / 20 | 9 |
| Scaled Morgan ridge | 11 / 20 | 9 |
| Without first / ParticleGAN | 11 / 20 | 9 |
| Forest | 10 / 20 | 9 |
| Full logistic | 10 / 20 | 10 |
| Full ridge | 10 / 20 | 10 |
| Published ChemBERTa | 10 / 20 | 7 |
| Without first / Example mean | 10 / 20 | 10 |
| Without first / Forced ParticleGAN | 10 / 20 | 10 |
| Without first / Local | 10 / 20 | 10 |
| Without first / ParticleGAN 22 | 10 / 20 | 10 |
| Without first / ParticleGAN 251 | 10 / 20 | 10 |
| Without first / Starting winner | 10 / 20 | 10 |
| Without networks / Forced ParticleGAN | 10 / 20 | 10 |
| Without networks / ParticleGAN 22 | 10 / 20 | 10 |
| Example mean | 9 / 20 | 9 |
| First ridge | 9 / 20 | 8 |
| Local | 9 / 20 | 9 |
| ParticleGAN | 9 / 20 | 9 |
| ParticleGAN 251 | 9 / 20 | 9 |
| Published tokenizer / Example mean | 9 / 20 | 9 |
| Published tokenizer / Local | 9 / 20 | 9 |
| Without networks / Fresh | 9 / 20 | 11 |
| Without networks / Local | 9 / 20 | 11 |
| Without networks / ParticleGAN | 9 / 20 | 11 |
| Without networks / ParticleGAN 251 | 9 / 20 | 11 |
| Without networks / Starting winner | 9 / 20 | 11 |
| Without other screens / Local | 9 / 20 | 11 |
| Fresh | 8 / 20 | 10 |
| Pairs / Example mean | 8 / 20 | 9 |
| ParticleGAN 22 | 8 / 20 | 10 |
| Published tokenizer / Fresh | 8 / 20 | 10 |
| Published tokenizer / Starting winner | 8 / 20 | 10 |
| Starting winner | 8 / 20 | 10 |
| Training winner | 8 / 20 | 10 |
| Without other screens / Example mean | 8 / 20 | 10 |
| Without other screens / Forced ParticleGAN | 8 / 20 | 12 |
| Without other screens / Fresh | 8 / 20 | 10 |
| Without other screens / ParticleGAN | 8 / 20 | 10 |
| Without other screens / ParticleGAN 22 | 8 / 20 | 10 |
| Without other screens / ParticleGAN 251 | 8 / 20 | 10 |
| Without other screens / Starting winner | 8 / 20 | 10 |
| Without first / Fresh | 7 / 20 | 13 |
| Without networks / Example mean | 7 / 20 | 11 |
| AID 1285 | 6 / 20 | 9 |
| AID 588674 | 6 / 20 | 7 |
| Scaled AID 1006 | 6 / 20 | 10 |
| Scaled AID 1285 | 6 / 20 | 9 |
| Scaled AID 588674 | 6 / 20 | 7 |
| Original call | 5 / 20 | 5 |
| Without structures / Forced ParticleGAN | 5 / 20 | 8 |
| Without structures / Fresh | 5 / 20 | 10 |
| Without structures / Local | 5 / 20 | 10 |
| Without structures / ParticleGAN | 5 / 20 | 10 |
| Without structures / ParticleGAN 22 | 5 / 20 | 10 |
| Without structures / ParticleGAN 251 | 5 / 20 | 10 |
| Without structures / Starting winner | 5 / 20 | 10 |
| AID 1006 | 4 / 20 | 10 |
| Availability | 4 / 20 | 6 |
| First only / Fresh | 4 / 20 | 3 |
| First only / Local | 4 / 20 | 3 |
| First only / ParticleGAN | 4 / 20 | 3 |
| First only / ParticleGAN 22 | 4 / 20 | 3 |
| First only / ParticleGAN 251 | 4 / 20 | 3 |
| First only / Starting winner | 4 / 20 | 3 |
| Negative log AC50 | 4 / 20 | 3 |
| Scaled Negative log AC50 | 4 / 20 | 3 |
| Without structures / Example mean | 3 / 20 | 8 |
| AID 1276 | 2 / 20 | 7 |
| AID 720511 | 2 / 20 | 7 |
| ALZ networks | 2 / 20 | 11 |
| First only / Forced ParticleGAN | 2 / 20 | 5 |
| Scaled AID 1276 | 2 / 20 | 6 |
| Scaled AID 720511 | 2 / 20 | 7 |
| Scaled ALZ networks | 2 / 20 | 11 |
| Shuffled / Forced ParticleGAN | 2 / 20 | 4 |
| Shuffled / Fresh | 2 / 20 | 9 |
| Shuffled / Local | 2 / 20 | 8 |
| Shuffled / ParticleGAN | 2 / 20 | 6 |
| Shuffled / ParticleGAN 22 | 2 / 20 | 10 |
| Shuffled / Starting winner | 2 / 20 | 9 |
| AID 588342 | 1 / 20 | 13 |
| Deposited score | 1 / 20 | 7 |
| Equal vote | 1 / 20 | 12 |
| First only / Example mean | 1 / 20 | 8 |
| Fit quality | 1 / 20 | 3 |
| Scaled AID 588342 | 1 / 20 | 12 |
| Scaled Deposited score | 1 / 20 | 7 |
| Scaled Fit quality | 1 / 20 | 3 |
| Shuffled / ParticleGAN 251 | 1 / 20 | 8 |
| Efficacy | 0 / 20 | 3 |
| Inhibition | 0 / 20 | 5 |
| Scaled Efficacy | 0 / 20 | 3 |
| Scaled Inhibition | 0 / 20 | 5 |
| Shuffled / Example mean | 0 / 20 | 6 |

### Alzheimer’s · which first readings justify a retest?

Above the fixed gene activity threshold on another plate. This does not establish a treatment effect. Retrospective development study. Hold out entire series and chemical families. Five choices per group, 20 in total. [Source](research/treatment/current_v17/RETEST_PLAN.md) · [Registered lists](research/rounds/2026-12-20-retest/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Average precision / Fresh | 6 / 20 | 0 |
| Average precision / ParticleGAN | 5 / 20 | 0 |
| Average precision / ParticleGAN 22 | 5 / 20 | 0 |
| Average precision / ParticleGAN 251 | 5 / 20 | 0 |
| Direct | 5 / 20 | 0 |
| First and level | 5 / 20 | 0 |
| Ordering / Forced ParticleGAN | 5 / 20 | 0 |
| Solvent | 5 / 20 | 0 |
| Without profiles / Fresh | 5 / 20 | 0 |
| Without profiles / Local | 5 / 20 | 0 |
| Average precision / Example mean | 4 / 20 | 0 |
| Average precision / Forced ParticleGAN | 4 / 20 | 0 |
| Average precision / Local | 4 / 20 | 0 |
| Average precision / Starting winner | 4 / 20 | 0 |
| Equal vote | 4 / 20 | 0 |
| Example mean | 4 / 20 | 0 |
| Generated | 4 / 20 | 0 |
| Ordering / Example mean | 4 / 20 | 0 |
| ParticleGAN 251 | 4 / 20 | 0 |
| RNA 0.1 | 4 / 20 | 0 |
| Without generated / Forced ParticleGAN | 4 / 20 | 0 |
| Without generated / ParticleGAN | 4 / 20 | 0 |
| Without generated / ParticleGAN 22 | 4 / 20 | 0 |
| Without generated / ParticleGAN 251 | 4 / 20 | 0 |
| Without profiles / Example mean | 4 / 20 | 0 |
| Without profiles / Forced ParticleGAN | 4 / 20 | 0 |
| Without profiles / ParticleGAN | 4 / 20 | 0 |
| Without profiles / ParticleGAN 22 | 4 / 20 | 0 |
| Without profiles / ParticleGAN 251 | 4 / 20 | 0 |
| Without profiles / Starting winner | 4 / 20 | 0 |
| Compressed | 3 / 20 | 0 |
| Fitted mixture | 3 / 20 | 0 |
| Forced ParticleGAN | 3 / 20 | 0 |
| Local | 3 / 20 | 0 |
| Ordering / Fresh | 3 / 20 | 0 |
| Ordering / ParticleGAN | 3 / 20 | 0 |
| Ordering / ParticleGAN 22 | 3 / 20 | 0 |
| Ordering / ParticleGAN 251 | 3 / 20 | 0 |
| Ordering / Starting winner | 3 / 20 | 0 |
| ParticleGAN | 3 / 20 | 0 |
| ParticleGAN 22 | 3 / 20 | 0 |
| RNA event | 3 / 20 | 0 |
| RNA neighbors | 3 / 20 | 0 |
| Starting winner | 3 / 20 | 0 |
| Without generated / Example mean | 3 / 20 | 0 |
| Without generated / Fresh | 3 / 20 | 0 |
| Without generated / Local | 3 / 20 | 0 |
| Without generated / Starting winner | 3 / 20 | 0 |
| Chemical ridge | 2 / 20 | 0 |
| Fresh | 2 / 20 | 0 |
| Ordering / Local | 2 / 20 | 0 |
| RNA 1 | 2 / 20 | 0 |
| RNA 10 | 1 / 20 | 0 |
| RNA cubic | 1 / 20 | 0 |
| RNA ranks | 1 / 20 | 0 |
| RNA signs | 1 / 20 | 0 |
| RNA quadratic | 0 / 20 | 0 |
| RNA size | 0 / 20 | 0 |

### Second gene · Daily abilities · molecule ranking

Nominal superiority in daily abilities. A test of ranking only. Larger effects, harms and replication are separate. Development comparison on previously observed trials with the same labels and budget. Do not combine panels. [Source](research/treatment/current_v17/SECOND_GENE_PLAN.md) · [Registered lists](research/rounds/2026-12-20-second-daily/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Both signs · Compressed | 1 / 4 | 2 |
| Both signs · Measured | 1 / 4 | 1 |
| Both signs · ParticleGAN | 1 / 4 | 2 |
| CellGemma tissue · ParticleGAN | 1 / 4 | 0 |
| CellGemma tissue · compressed | 1 / 4 | 0 |
| CellGemma tissue · measured | 1 / 4 | 1 |
| Even points · Compressed | 1 / 4 | 1 |
| Even points · Measured | 1 / 4 | 1 |
| Even points · ParticleGAN | 1 / 4 | 1 |
| First gene replay · Compressed | 1 / 4 | 0 |
| First gene replay · Measured | 1 / 4 | 1 |
| First gene replay · ParticleGAN | 1 / 4 | 0 |
| Negative only · Compressed | 1 / 4 | 1 |
| Negative only · Measured | 1 / 4 | 1 |
| Negative only · ParticleGAN | 1 / 4 | 1 |
| Number of drugs | 1 / 4 | 0 |
| Odd points · Compressed | 1 / 4 | 2 |
| Odd points · Measured | 1 / 4 | 1 |
| Odd points · ParticleGAN | 1 / 4 | 2 |
| Other indications | 1 / 4 | 1 |
| Positive only · Compressed | 1 / 4 | 0 |
| Study size | 1 / 4 | 0 |
| Alphabetical | 0 / 4 | 2 |
| CellGemma blood 63060 · ParticleGAN | 0 / 4 | 2 |
| CellGemma blood 63060 · complete | 0 / 4 | 0 |
| CellGemma blood 63060 · compressed | 0 / 4 | 1 |
| CellGemma blood 63060 · measured | 0 / 4 | 0 |
| CellGemma blood 63061 · ParticleGAN | 0 / 4 | 0 |
| CellGemma blood 63061 · complete | 0 / 4 | 3 |
| CellGemma blood 63061 · compressed | 0 / 4 | 3 |
| CellGemma blood 63061 · measured | 0 / 4 | 3 |
| CellGemma tissue and blood · ParticleGAN | 0 / 4 | 1 |
| CellGemma tissue and blood · compressed | 0 / 4 | 1 |
| CellGemma tissue and blood · measured | 0 / 4 | 1 |
| CellGemma tissue difference · ParticleGAN | 0 / 4 | 0 |
| CellGemma tissue difference · compressed | 0 / 4 | 0 |
| CellGemma tissue difference · measured | 0 / 4 | 2 |
| Compressed target | 0 / 4 | 1 |
| Measured target | 0 / 4 | 1 |
| ParticleGAN target | 0 / 4 | 1 |
| Positive only · Measured | 0 / 4 | 1 |
| Positive only · ParticleGAN | 0 / 4 | 0 |
| Reference target activity | 0 / 4 | 2 |
| Subtract reference · Compressed | 0 / 4 | 0 |
| Subtract reference · Measured | 0 / 4 | 0 |
| Subtract reference · ParticleGAN | 0 / 4 | 1 |

### Second gene · Additional placebo comparisons · CellGemma and molecule

Favorable estimate on one specified primary measure with a two-sided P below 0.05 or a 95% interval excluding no effect. Development comparison on previously observed trials with the same labels and budget. Do not combine panels. [Source](research/treatment/current_v17/SECOND_GENE_PLAN.md) · [Registered lists](research/rounds/2026-12-20-second-primary/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Both signs · Compressed | 1 / 4 | 0 |
| Both signs · Measured | 1 / 4 | 0 |
| Both signs · ParticleGAN | 1 / 4 | 0 |
| CellGemma reversal with Compressed change | 1 / 4 | 0 |
| CellGemma reversal with Measured change | 1 / 4 | 0 |
| CellGemma reversal with ParticleGAN v21 | 1 / 4 | 0 |
| Even points · Compressed | 1 / 4 | 0 |
| Even points · Measured | 1 / 4 | 0 |
| First gene replay · Compressed | 1 / 4 | 0 |
| First gene replay · Measured | 1 / 4 | 0 |
| First gene replay · ParticleGAN | 1 / 4 | 0 |
| Negative only · Compressed | 1 / 4 | 0 |
| Negative only · Measured | 1 / 4 | 0 |
| Negative only · ParticleGAN | 1 / 4 | 0 |
| Number of drugs | 1 / 4 | 0 |
| Odd points · Compressed | 1 / 4 | 0 |
| Odd points · Measured | 1 / 4 | 0 |
| Odd points · ParticleGAN | 1 / 4 | 0 |
| Positive only · Compressed | 1 / 4 | 0 |
| Positive only · Measured | 1 / 4 | 0 |
| Positive only · ParticleGAN | 1 / 4 | 0 |
| CellGemma change with Compressed change | 0 / 4 | 1 |
| CellGemma change with Measured change | 0 / 4 | 1 |
| CellGemma change with ParticleGAN v21 | 0 / 4 | 1 |
| Compressed change | 0 / 4 | 1 |
| Enrollment | 0 / 4 | 0 |
| Even points · ParticleGAN | 0 / 4 | 0 |
| Joint v17 | 0 / 4 | 1 |
| Measured change | 0 / 4 | 1 |
| Other indications | 0 / 4 | 3 |
| ParticleGAN v21 | 0 / 4 | 2 |
| Reference abundance | 0 / 4 | 2 |
| Separate v17 | 0 / 4 | 2 |
| Subtract reference · Compressed | 0 / 4 | 2 |
| Subtract reference · Measured | 0 / 4 | 1 |
| Subtract reference · ParticleGAN | 0 / 4 | 1 |

### Allowing negative weights in the search

Thioflavin T inhibition and inactive optical control. A missing result earns no pass. Retrospective. Five choices per held group of chemical families. Earlier assay results were known. [Source](research/treatment/current_v17/SIGNED_PLAN.md) · [Registered lists](research/rounds/2026-12-20-signed/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Joint First forest | 12 / 20 | 7 |
| Joint Full forest | 12 / 20 | 7 |
| Positive Local | 12 / 20 | 8 |
| Equal vote | 11 / 20 | 8 |
| Example mean | 11 / 20 | 9 |
| First logistic | 11 / 20 | 6 |
| Fixed examples | 11 / 20 | 9 |
| Fixed examples round 1 | 11 / 20 | 9 |
| Fixed examples round 2 | 11 / 20 | 9 |
| Fixed examples round 3 | 11 / 20 | 9 |
| Joint Full logistic | 11 / 20 | 8 |
| Minimum Full forest | 11 / 20 | 7 |
| ParticleGAN 251 | 11 / 20 | 9 |
| Positive Covariance | 11 / 20 | 9 |
| Positive Fixed examples | 11 / 20 | 9 |
| Positive Fresh | 11 / 20 | 9 |
| Positive feedback | 11 / 20 | 9 |
| Positive first round | 11 / 20 | 9 |
| Previous component search | 11 / 20 | 9 |
| Product Full forest | 11 / 20 | 9 |
| Round 1 | 11 / 20 | 9 |
| Round 2 | 11 / 20 | 9 |
| Round 3 | 11 / 20 | 9 |
| Starting winner | 11 / 20 | 8 |
| Average Full logistic | 10 / 20 | 10 |
| Covariance | 10 / 20 | 10 |
| Forest | 10 / 20 | 9 |
| Fresh | 10 / 20 | 10 |
| Fresh round 1 | 10 / 20 | 9 |
| Fresh round 2 | 10 / 20 | 10 |
| Fresh round 3 | 10 / 20 | 10 |
| Full logistic | 10 / 20 | 10 |
| Full ridge | 10 / 20 | 10 |
| Local round 1 | 10 / 20 | 9 |
| Local round 2 | 10 / 20 | 10 |
| Local round 3 | 10 / 20 | 10 |
| Minimum Full logistic | 10 / 20 | 9 |
| Product Full logistic | 10 / 20 | 10 |
| Stack forest | 10 / 20 | 10 |
| Stack logistic | 10 / 20 | 9 |
| Covariance round 1 | 9 / 20 | 11 |
| Covariance round 2 | 9 / 20 | 11 |
| Earlier ParticleGAN | 9 / 20 | 9 |
| Joint First boosting | 9 / 20 | 9 |
| Local | 9 / 20 | 11 |
| ParticleGAN | 9 / 20 | 11 |
| ParticleGAN 22 | 9 / 20 | 11 |
| Product consensus | 9 / 20 | 10 |
| Stack ridge | 9 / 20 | 9 |
| Average First boosting | 8 / 20 | 11 |
| Average First forest | 8 / 20 | 10 |
| Covariance round 3 | 8 / 20 | 12 |
| Minimum First forest | 8 / 20 | 8 |
| Product First boosting | 8 / 20 | 10 |
| Product First forest | 8 / 20 | 9 |
| Average Full forest | 7 / 20 | 13 |
| Minimum First boosting | 7 / 20 | 11 |
| Minimum First logistic | 7 / 20 | 12 |
| Average First logistic | 4 / 20 | 13 |
| Joint First logistic | 4 / 20 | 14 |
| Positive Shuffled | 4 / 20 | 9 |
| Product First logistic | 4 / 20 | 13 |
| Shuffled | 4 / 20 | 8 |
| Deposited score | 1 / 20 | 7 |
| Readable | 1 / 20 | 11 |

### Alzheimer’s · low energy in neurons · three cell screens

Alzheimer’s · low energy in neurons. One hit means a laboratory warning that needs a tissue check. Four chemical family groups. Five picks per group. Other tissues supplied where stated. [Source](research/treatment/current_v17/THREE_FIT_PLAN.md) · [Registered lists](research/rounds/2026-12-20-three/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Count at 10 | 12 / 20 | 0 |
| Fresh | 12 / 20 | 0 |
| ParticleGAN 22 | 12 / 20 | 0 |
| Starting winner | 12 / 20 | 0 |
| Strongest individual | 12 / 20 | 0 |
| Without CellGemma / Local | 12 / 20 | 0 |
| Without CellGemma / Starting winner | 12 / 20 | 0 |
| Without generated / Fresh | 12 / 20 | 0 |
| Without generated / ParticleGAN | 12 / 20 | 0 |
| Without generated / ParticleGAN 22 | 12 / 20 | 0 |
| Without generated / ParticleGAN 251 | 12 / 20 | 0 |
| Without generated / Starting winner | 12 / 20 | 0 |
| Without other assays / Fresh | 12 / 20 | 0 |
| Without other assays / Local | 12 / 20 | 0 |
| Without other assays / ParticleGAN | 12 / 20 | 0 |
| Without other assays / ParticleGAN 22 | 12 / 20 | 0 |
| Without other assays / ParticleGAN 251 | 12 / 20 | 0 |
| Without other assays / Starting winner | 12 / 20 | 0 |
| ParticleGAN | 11 / 20 | 0 |
| Count at 3.33 | 10 / 20 | 0 |
| Local states only / Forced ParticleGAN | 10 / 20 | 0 |
| Local states only / Fresh | 10 / 20 | 0 |
| Local states only / Local | 10 / 20 | 0 |
| Local states only / ParticleGAN | 10 / 20 | 0 |
| Local states only / ParticleGAN 22 | 10 / 20 | 0 |
| Local states only / ParticleGAN 251 | 10 / 20 | 0 |
| Local states only / Starting winner | 10 / 20 | 0 |
| Without CellGemma / Fresh | 10 / 20 | 0 |
| Without CellGemma / ParticleGAN | 10 / 20 | 0 |
| Without CellGemma / ParticleGAN 22 | 10 / 20 | 0 |
| Without CellGemma / ParticleGAN 251 | 10 / 20 | 0 |
| Without generated / Example mean | 10 / 20 | 0 |
| Without generated / Forced ParticleGAN | 10 / 20 | 0 |
| Without other assays / Forced ParticleGAN | 10 / 20 | 0 |
| Local states only / Example mean | 9 / 20 | 0 |
| Mean vote | 9 / 20 | 0 |
| Other bone | 9 / 20 | 0 |
| Other bone indicator | 9 / 20 | 0 |
| Without generated / Local | 9 / 20 | 0 |
| Example mean | 8 / 20 | 0 |
| Forced ParticleGAN | 8 / 20 | 0 |
| ParticleGAN 251 | 8 / 20 | 0 |
| Two assay regression | 8 / 20 | 0 |
| Local | 7 / 20 | 0 |
| Max percentile | 7 / 20 | 0 |
| Other assays only / Forced ParticleGAN | 7 / 20 | 0 |
| Other assays only / Fresh | 7 / 20 | 0 |
| Other assays only / Local | 7 / 20 | 0 |
| Other assays only / ParticleGAN | 7 / 20 | 0 |
| Other assays only / ParticleGAN 22 | 7 / 20 | 0 |
| Other assays only / ParticleGAN 251 | 7 / 20 | 0 |
| Other assays only / Starting winner | 7 / 20 | 0 |
| Pairs / Example mean | 7 / 20 | 0 |
| Pairs / Fresh | 7 / 20 | 0 |
| Without CellGemma / Forced ParticleGAN | 7 / 20 | 0 |
| Pairs / Forced ParticleGAN | 6 / 20 | 0 |
| Pairs / Local | 6 / 20 | 0 |
| Pairs / ParticleGAN | 6 / 20 | 0 |
| Pairs / ParticleGAN 251 | 6 / 20 | 0 |
| Pairs / Starting winner | 6 / 20 | 0 |
| Regression without other assays | 6 / 20 | 0 |
| Without other assays / Example mean | 6 / 20 | 0 |
| Full regression | 5 / 20 | 0 |
| Full ridge | 5 / 20 | 0 |
| Other assays only / Example mean | 5 / 20 | 0 |
| Pairs / ParticleGAN 22 | 5 / 20 | 0 |
| Without CellGemma / Example mean | 5 / 20 | 0 |
| CellGemma only / Example mean | 4 / 20 | 0 |
| CellGemma projected | 4 / 20 | 0 |
| Other air indicator | 4 / 20 | 0 |
| RNA ridge | 4 / 20 | 0 |
| Shuffled / ParticleGAN | 4 / 20 | 0 |
| Shuffled / ParticleGAN 251 | 4 / 20 | 0 |
| Without labs / Example mean | 4 / 20 | 0 |
| Without labs / Forced ParticleGAN | 4 / 20 | 0 |
| Without labs / Fresh | 4 / 20 | 0 |
| Without labs / Local | 4 / 20 | 0 |
| Without labs / ParticleGAN | 4 / 20 | 0 |
| Without labs / ParticleGAN 22 | 4 / 20 | 0 |
| Without labs / ParticleGAN 251 | 4 / 20 | 0 |
| Without labs / Starting winner | 4 / 20 | 0 |
| CellGemma air generated | 3 / 20 | 0 |
| CellGemma bone generated | 3 / 20 | 0 |
| CellGemma reference | 3 / 20 | 0 |
| Chemistry neighbors | 3 / 20 | 0 |
| Image ridge | 3 / 20 | 0 |
| Mean percentile | 3 / 20 | 0 |
| Other air | 3 / 20 | 0 |
| Shuffled / Forced ParticleGAN | 3 / 20 | 0 |
| Shuffled / Fresh | 3 / 20 | 0 |
| Shuffled / Local | 3 / 20 | 0 |
| Shuffled / ParticleGAN 22 | 3 / 20 | 0 |
| Shuffled / Starting winner | 3 / 20 | 0 |
| CellGemma only / Forced ParticleGAN | 2 / 20 | 0 |
| CellGemma only / Fresh | 2 / 20 | 0 |
| CellGemma only / Local | 2 / 20 | 0 |
| CellGemma only / ParticleGAN | 2 / 20 | 0 |
| CellGemma only / ParticleGAN 22 | 2 / 20 | 0 |
| CellGemma only / ParticleGAN 251 | 2 / 20 | 0 |
| CellGemma only / Starting winner | 2 / 20 | 0 |
| Chemistry ridge | 2 / 20 | 0 |
| Availability only | 1 / 20 | 0 |
| CellGemma bone5 | 1 / 20 | 0 |
| CellGemma direct | 1 / 20 | 0 |
| CellGemma generated | 1 / 20 | 0 |
| Shuffled / Example mean | 1 / 20 | 0 |

### Which medicine in each of 13 trials had fewer serious reports?

An exact two-sided 95% interval below equal odds for the chosen medicine on “Dementia Alzheimer's type”. Retain all missing or inconclusive outcomes. Development comparison. One decision per trial. Same medicines may recur. A tie uses a slot and stays unresolved. Do not treat slots as independent treatments. [Source](research/treatment/current_v17/ADDITIONAL_PLAN.md) · [Registered lists](research/rounds/2026-12-21-additional-pairs/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Alphabetical | 0 / 13 | 13 |
| Compressed target | 0 / 13 | 13 |
| Compressed · Both signs | 0 / 13 | 13 |
| Compressed · Even points | 0 / 13 | 13 |
| Compressed · First gene replay | 0 / 13 | 13 |
| Compressed · Negative only | 0 / 13 | 13 |
| Compressed · Odd points | 0 / 13 | 13 |
| Compressed · Positive only | 0 / 13 | 13 |
| Compressed · Subtract reference | 0 / 13 | 13 |
| Measured target | 0 / 13 | 13 |
| Measured · Both signs | 0 / 13 | 13 |
| Measured · Even points | 0 / 13 | 13 |
| Measured · First gene replay | 0 / 13 | 13 |
| Measured · Negative only | 0 / 13 | 13 |
| Measured · Odd points | 0 / 13 | 13 |
| Measured · Positive only | 0 / 13 | 13 |
| Measured · Subtract reference | 0 / 13 | 13 |
| Number of drugs | 0 / 13 | 13 |
| Other indications | 0 / 13 | 13 |
| ParticleGAN target | 0 / 13 | 13 |
| ParticleGAN · Both signs | 0 / 13 | 13 |
| ParticleGAN · Even points | 0 / 13 | 13 |
| ParticleGAN · First gene replay | 0 / 13 | 13 |
| ParticleGAN · Negative only | 0 / 13 | 13 |
| ParticleGAN · Odd points | 0 / 13 | 13 |
| ParticleGAN · Positive only | 0 / 13 | 13 |
| ParticleGAN · Subtract reference | 0 / 13 | 13 |
| Reference target activity | 0 / 13 | 13 |
| Study size | 0 / 13 | 13 |

### Testing a fifth choice by agreement

Thioflavin T inhibition and inactive optical control. A missing result earns no pass. Retrospective. Five choices per held group of chemical families. Earlier assay results were known. [Source](research/treatment/current_v17/AGREEMENT_PLAN.md) · [Registered lists](research/rounds/2026-12-21-agreement/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Joint First forest | 12 / 20 | 7 |
| Joint Full forest | 12 / 20 | 7 |
| Positive Local | 12 / 20 | 8 |
| Covariance change | 11 / 20 | 8 |
| Covariance points | 11 / 20 | 9 |
| Covariance votes | 11 / 20 | 9 |
| Equal vote | 11 / 20 | 8 |
| Example mean | 11 / 20 | 9 |
| First logistic | 11 / 20 | 6 |
| Fixed examples | 11 / 20 | 9 |
| Fixed examples round 1 | 11 / 20 | 9 |
| Fixed examples round 2 | 11 / 20 | 9 |
| Fixed examples round 3 | 11 / 20 | 9 |
| Joint Full logistic | 11 / 20 | 8 |
| Local votes | 11 / 20 | 9 |
| Minimum Full forest | 11 / 20 | 7 |
| ParticleGAN 251 | 11 / 20 | 9 |
| ParticleGAN votes | 11 / 20 | 9 |
| Positive Covariance | 11 / 20 | 9 |
| Positive Fixed examples | 11 / 20 | 9 |
| Positive Fresh | 11 / 20 | 9 |
| Positive feedback | 11 / 20 | 9 |
| Positive first round | 11 / 20 | 9 |
| Previous component search | 11 / 20 | 9 |
| Product Full forest | 11 / 20 | 9 |
| Round 1 | 11 / 20 | 9 |
| Round 2 | 11 / 20 | 9 |
| Round 3 | 11 / 20 | 9 |
| Starting winner | 11 / 20 | 8 |
| Average Full logistic | 10 / 20 | 10 |
| Covariance | 10 / 20 | 10 |
| Fixed examples points | 10 / 20 | 10 |
| Fixed examples votes | 10 / 20 | 9 |
| Forest | 10 / 20 | 9 |
| Fresh | 10 / 20 | 10 |
| Fresh round 1 | 10 / 20 | 9 |
| Fresh round 2 | 10 / 20 | 10 |
| Fresh round 3 | 10 / 20 | 10 |
| Full logistic | 10 / 20 | 10 |
| Full ridge | 10 / 20 | 10 |
| Initial agreement | 10 / 20 | 9 |
| Local points | 10 / 20 | 10 |
| Local round 1 | 10 / 20 | 9 |
| Local round 2 | 10 / 20 | 10 |
| Local round 3 | 10 / 20 | 10 |
| Minimum Full logistic | 10 / 20 | 9 |
| ParticleGAN points | 10 / 20 | 10 |
| Product Full logistic | 10 / 20 | 10 |
| Stack forest | 10 / 20 | 10 |
| Stack logistic | 10 / 20 | 9 |
| Covariance round 1 | 9 / 20 | 11 |
| Covariance round 2 | 9 / 20 | 11 |
| Earlier ParticleGAN | 9 / 20 | 9 |
| Fresh change | 9 / 20 | 7 |
| Joint First boosting | 9 / 20 | 9 |
| Local | 9 / 20 | 11 |
| ParticleGAN | 9 / 20 | 11 |
| ParticleGAN 22 | 9 / 20 | 11 |
| Product consensus | 9 / 20 | 10 |
| Signed winner | 9 / 20 | 11 |
| Stack ridge | 9 / 20 | 9 |
| Average First boosting | 8 / 20 | 11 |
| Average First forest | 8 / 20 | 10 |
| Covariance round 3 | 8 / 20 | 12 |
| Fixed examples change | 8 / 20 | 11 |
| Local change | 8 / 20 | 11 |
| Minimum First forest | 8 / 20 | 8 |
| Product First boosting | 8 / 20 | 10 |
| Product First forest | 8 / 20 | 9 |
| Average Full forest | 7 / 20 | 13 |
| Minimum First boosting | 7 / 20 | 11 |
| Minimum First logistic | 7 / 20 | 12 |
| Fresh points | 6 / 20 | 7 |
| Fresh votes | 6 / 20 | 7 |
| Average First logistic | 4 / 20 | 13 |
| Joint First logistic | 4 / 20 | 14 |
| Positive Shuffled | 4 / 20 | 9 |
| Product First logistic | 4 / 20 | 13 |
| Shuffled | 4 / 20 | 8 |
| Shuffled change | 3 / 20 | 11 |
| Deposited score | 1 / 20 | 7 |
| Readable | 1 / 20 | 11 |

### Alzheimer’s · learning neural RNA

A positive mean direct brain RNA score at both concentrations. Retrospective. Pick five in each of two held-out blocks. Remove related drugs from training. [Source](research/treatment/current_v17/CALIBRATION_PLAN.md) · [Registered lists](research/rounds/2026-12-21-calibration/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Raw Compressed | 5 / 10 | 0 |
| Chemistry | 4 / 10 | 0 |
| Chemistry + Compressed | 4 / 10 | 0 |
| Chemistry + Measured | 4 / 10 | 0 |
| Chemistry + ParticleGAN | 4 / 10 | 0 |
| Chemistry + Tissue | 4 / 10 | 0 |
| Chemistry + Vehicle | 4 / 10 | 0 |
| Projection | 4 / 10 | 0 |
| Raw Measured | 4 / 10 | 0 |
| Raw ParticleGAN | 4 / 10 | 0 |
| Raw Tissue | 4 / 10 | 0 |
| Raw Vehicle | 4 / 10 | 0 |
| Shuffled training | 4 / 10 | 0 |
| Fit Tissue | 3 / 10 | 0 |
| Three neighbors | 3 / 10 | 0 |
| Amount | 2 / 10 | 0 |
| Fit Compressed | 2 / 10 | 0 |
| Fit Measured | 2 / 10 | 0 |
| Fit ParticleGAN | 2 / 10 | 0 |
| Fit Vehicle | 2 / 10 | 0 |
| Training mean | 2 / 10 | 0 |

### Daily abilities · Additional controls · molecule

Nominal superiority on the selected patient outcome. Harms and clinical size assessed separately. Retrospective comparison of interventions with matched placebo or common background. Select the largest trial per drug. [Source](research/treatment/current_v17/COMPARATORS_PLAN.md) · [Registered lists](research/rounds/2026-12-21-comparators-molecule/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Alphabetical | 0 / 2 | 2 |
| Both signs · Compressed | 0 / 2 | 0 |
| Both signs · Measured | 0 / 2 | 0 |
| Both signs · ParticleGAN | 0 / 2 | 0 |
| Compressed target | 0 / 2 | 2 |
| Even points · Compressed | 0 / 2 | 0 |
| Even points · Measured | 0 / 2 | 0 |
| Even points · ParticleGAN | 0 / 2 | 0 |
| First gene replay · Compressed | 0 / 2 | 1 |
| First gene replay · Measured | 0 / 2 | 1 |
| First gene replay · ParticleGAN | 0 / 2 | 1 |
| Measured target | 0 / 2 | 2 |
| Negative only · Compressed | 0 / 2 | 0 |
| Negative only · Measured | 0 / 2 | 0 |
| Negative only · ParticleGAN | 0 / 2 | 0 |
| Number of drugs | 0 / 2 | 1 |
| Odd points · Compressed | 0 / 2 | 0 |
| Odd points · Measured | 0 / 2 | 0 |
| Odd points · ParticleGAN | 0 / 2 | 0 |
| Other indications | 0 / 2 | 1 |
| ParticleGAN target | 0 / 2 | 2 |
| Positive only · Compressed | 0 / 2 | 1 |
| Positive only · Measured | 0 / 2 | 1 |
| Positive only · ParticleGAN | 0 / 2 | 1 |
| Reference target activity | 0 / 2 | 2 |
| Study size | 0 / 2 | 1 |
| Subtract reference · Compressed | 0 / 2 | 1 |
| Subtract reference · Measured | 0 / 2 | 1 |
| Subtract reference · ParticleGAN | 0 / 2 | 1 |

### Daily abilities · Additional controls · target

Nominal superiority on the selected patient outcome. Harms and clinical size assessed separately. Retrospective comparison of interventions with matched placebo or common background. Select the largest trial per drug. [Source](research/treatment/current_v17/COMPARATORS_PLAN.md) · [Registered lists](research/rounds/2026-12-21-comparators-target/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Alphabetical | 0 / 3 | 2 |
| Compressed target | 0 / 3 | 1 |
| Measured target | 0 / 3 | 1 |
| Number of drugs | 0 / 3 | 2 |
| Other indications | 0 / 3 | 2 |
| ParticleGAN target | 0 / 3 | 1 |
| Reference target activity | 0 / 3 | 1 |
| Study size | 0 / 3 | 1 |

### Longer responses · Daily abilities · molecule ranking

Nominal superiority in daily abilities. A test of ranking only. Larger effects, harms and replication are separate. Retrospective comparison on known outcomes with frozen daily and primary panels. Do not combine panels. [Source](research/treatment/current_v17/FULL_DECODER_PLAN.md) · [Registered lists](research/rounds/2026-12-21-decoder-daily/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| 1,024 tokens · Measured · Seed 61 | 2 / 4 | 0 |
| 1,024 tokens · ParticleGAN · Mean vector | 2 / 4 | 0 |
| 1,024 tokens · ParticleGAN · Seed 127 | 2 / 4 | 0 |
| 8,192 tokens · ParticleGAN | 2 / 4 | 0 |
| 8,192 tokens · ParticleGAN · Seed 127 | 2 / 4 | 0 |
| 1,024 tokens · Compressed | 1 / 4 | 0 |
| 1,024 tokens · Compressed · Mean vector | 1 / 4 | 0 |
| 1,024 tokens · Compressed · Seed 127 | 1 / 4 | 0 |
| 1,024 tokens · Compressed · Seed 293 | 1 / 4 | 1 |
| 1,024 tokens · Compressed · Seed 61 | 1 / 4 | 0 |
| 1,024 tokens · Measured | 1 / 4 | 1 |
| 1,024 tokens · Measured · Mean vector | 1 / 4 | 0 |
| 1,024 tokens · Measured · Seed 127 | 1 / 4 | 2 |
| 1,024 tokens · Measured · Seed 293 | 1 / 4 | 1 |
| 1,024 tokens · ParticleGAN | 1 / 4 | 0 |
| 1,024 tokens · ParticleGAN · Seed 293 | 1 / 4 | 0 |
| 1,024 tokens · ParticleGAN · Seed 61 | 1 / 4 | 2 |
| 8,192 tokens · Compressed | 1 / 4 | 1 |
| 8,192 tokens · Compressed · Mean vector | 1 / 4 | 1 |
| 8,192 tokens · Compressed · Seed 127 | 1 / 4 | 0 |
| 8,192 tokens · Compressed · Seed 293 | 1 / 4 | 2 |
| 8,192 tokens · Compressed · Seed 61 | 1 / 4 | 1 |
| 8,192 tokens · Measured | 1 / 4 | 1 |
| 8,192 tokens · Measured · Mean vector | 1 / 4 | 1 |
| 8,192 tokens · Measured · Seed 127 | 1 / 4 | 0 |
| 8,192 tokens · Measured · Seed 61 | 1 / 4 | 1 |
| 8,192 tokens · ParticleGAN · Mean vector | 1 / 4 | 0 |
| 8,192 tokens · ParticleGAN · Seed 293 | 1 / 4 | 0 |
| 8,192 tokens · ParticleGAN · Seed 61 | 1 / 4 | 1 |
| Both signs · Compressed | 1 / 4 | 2 |
| Both signs · Measured | 1 / 4 | 1 |
| Both signs · ParticleGAN | 1 / 4 | 2 |
| CellGemma tissue · ParticleGAN | 1 / 4 | 0 |
| CellGemma tissue · compressed | 1 / 4 | 0 |
| CellGemma tissue · measured | 1 / 4 | 1 |
| Even points · Compressed | 1 / 4 | 1 |
| Even points · Measured | 1 / 4 | 1 |
| Even points · ParticleGAN | 1 / 4 | 1 |
| First gene replay · Compressed | 1 / 4 | 0 |
| First gene replay · Measured | 1 / 4 | 1 |
| First gene replay · ParticleGAN | 1 / 4 | 0 |
| Negative only · Compressed | 1 / 4 | 1 |
| Negative only · Measured | 1 / 4 | 1 |
| Negative only · ParticleGAN | 1 / 4 | 1 |
| Number of drugs | 1 / 4 | 0 |
| Odd points · Compressed | 1 / 4 | 2 |
| Odd points · Measured | 1 / 4 | 1 |
| Odd points · ParticleGAN | 1 / 4 | 2 |
| Other indications | 1 / 4 | 1 |
| Positive only · Compressed | 1 / 4 | 0 |
| Signed presence · Compressed · Seed 127 | 1 / 4 | 1 |
| Signed presence · Measured · Seed 61 | 1 / 4 | 1 |
| Study size | 1 / 4 | 0 |
| 8,192 tokens · Measured · Seed 293 | 0 / 4 | 0 |
| Alphabetical | 0 / 4 | 2 |
| CellGemma blood 63060 · ParticleGAN | 0 / 4 | 2 |
| CellGemma blood 63060 · complete | 0 / 4 | 0 |
| CellGemma blood 63060 · compressed | 0 / 4 | 1 |
| CellGemma blood 63060 · measured | 0 / 4 | 0 |
| CellGemma blood 63061 · ParticleGAN | 0 / 4 | 0 |
| CellGemma blood 63061 · complete | 0 / 4 | 3 |
| CellGemma blood 63061 · compressed | 0 / 4 | 3 |
| CellGemma blood 63061 · measured | 0 / 4 | 3 |
| CellGemma tissue and blood · ParticleGAN | 0 / 4 | 1 |
| CellGemma tissue and blood · compressed | 0 / 4 | 1 |
| CellGemma tissue and blood · measured | 0 / 4 | 1 |
| CellGemma tissue difference · ParticleGAN | 0 / 4 | 0 |
| CellGemma tissue difference · compressed | 0 / 4 | 0 |
| CellGemma tissue difference · measured | 0 / 4 | 2 |
| Compressed target | 0 / 4 | 1 |
| Measured target | 0 / 4 | 1 |
| ParticleGAN target | 0 / 4 | 1 |
| Positive only · Measured | 0 / 4 | 1 |
| Positive only · ParticleGAN | 0 / 4 | 0 |
| Reference target activity | 0 / 4 | 2 |
| Signed presence · Compressed | 0 / 4 | 1 |
| Signed presence · Compressed · Mean vector | 0 / 4 | 1 |
| Signed presence · Compressed · Seed 293 | 0 / 4 | 1 |
| Signed presence · Compressed · Seed 61 | 0 / 4 | 1 |
| Signed presence · Measured | 0 / 4 | 2 |
| Signed presence · Measured · Mean vector | 0 / 4 | 1 |
| Signed presence · Measured · Seed 127 | 0 / 4 | 2 |
| Signed presence · Measured · Seed 293 | 0 / 4 | 0 |
| Signed presence · ParticleGAN | 0 / 4 | 1 |
| Signed presence · ParticleGAN · Mean vector | 0 / 4 | 1 |
| Signed presence · ParticleGAN · Seed 127 | 0 / 4 | 2 |
| Signed presence · ParticleGAN · Seed 293 | 0 / 4 | 2 |
| Signed presence · ParticleGAN · Seed 61 | 0 / 4 | 1 |
| Subtract reference · Compressed | 0 / 4 | 0 |
| Subtract reference · Measured | 0 / 4 | 0 |
| Subtract reference · ParticleGAN | 0 / 4 | 1 |

### Longer responses · Additional placebo comparisons · CellGemma and molecule

Favorable estimate on one specified primary measure with a two-sided P below 0.05 or a 95% interval excluding no effect. Retrospective comparison on known outcomes with frozen daily and primary panels. Do not combine panels. [Source](research/treatment/current_v17/FULL_DECODER_PLAN.md) · [Registered lists](research/rounds/2026-12-21-decoder-primary/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| 1,024 tokens · Compressed | 1 / 4 | 0 |
| 1,024 tokens · Compressed · Mean vector | 1 / 4 | 0 |
| 1,024 tokens · Compressed · Seed 293 | 1 / 4 | 1 |
| 1,024 tokens · Compressed · Seed 61 | 1 / 4 | 0 |
| 1,024 tokens · Measured · Mean vector | 1 / 4 | 1 |
| 1,024 tokens · Measured · Seed 61 | 1 / 4 | 0 |
| 1,024 tokens · ParticleGAN | 1 / 4 | 0 |
| 1,024 tokens · ParticleGAN · Mean vector | 1 / 4 | 0 |
| 1,024 tokens · ParticleGAN · Seed 127 | 1 / 4 | 0 |
| 1,024 tokens · ParticleGAN · Seed 61 | 1 / 4 | 1 |
| 8,192 tokens · Compressed | 1 / 4 | 1 |
| 8,192 tokens · Compressed · Mean vector | 1 / 4 | 1 |
| 8,192 tokens · Compressed · Seed 293 | 1 / 4 | 1 |
| 8,192 tokens · Compressed · Seed 61 | 1 / 4 | 1 |
| 8,192 tokens · Measured | 1 / 4 | 1 |
| 8,192 tokens · Measured · Mean vector | 1 / 4 | 1 |
| 8,192 tokens · Measured · Seed 127 | 1 / 4 | 1 |
| 8,192 tokens · Measured · Seed 293 | 1 / 4 | 1 |
| 8,192 tokens · Measured · Seed 61 | 1 / 4 | 1 |
| 8,192 tokens · ParticleGAN | 1 / 4 | 0 |
| 8,192 tokens · ParticleGAN · Mean vector | 1 / 4 | 0 |
| 8,192 tokens · ParticleGAN · Seed 127 | 1 / 4 | 0 |
| Both signs · Compressed | 1 / 4 | 0 |
| Both signs · Measured | 1 / 4 | 0 |
| Both signs · ParticleGAN | 1 / 4 | 0 |
| CellGemma reversal with Compressed change | 1 / 4 | 0 |
| CellGemma reversal with Measured change | 1 / 4 | 0 |
| CellGemma reversal with ParticleGAN v21 | 1 / 4 | 0 |
| Even points · Compressed | 1 / 4 | 0 |
| Even points · Measured | 1 / 4 | 0 |
| First gene replay · Compressed | 1 / 4 | 0 |
| First gene replay · Measured | 1 / 4 | 0 |
| First gene replay · ParticleGAN | 1 / 4 | 0 |
| Negative only · Compressed | 1 / 4 | 0 |
| Negative only · Measured | 1 / 4 | 0 |
| Negative only · ParticleGAN | 1 / 4 | 0 |
| Number of drugs | 1 / 4 | 0 |
| Odd points · Compressed | 1 / 4 | 0 |
| Odd points · Measured | 1 / 4 | 0 |
| Odd points · ParticleGAN | 1 / 4 | 0 |
| Positive only · Compressed | 1 / 4 | 0 |
| Positive only · Measured | 1 / 4 | 0 |
| Positive only · ParticleGAN | 1 / 4 | 0 |
| Signed presence · Compressed · Mean vector | 1 / 4 | 1 |
| Signed presence · Compressed · Seed 127 | 1 / 4 | 1 |
| Signed presence · ParticleGAN · Seed 61 | 1 / 4 | 0 |
| 1,024 tokens · Compressed · Seed 127 | 0 / 4 | 0 |
| 1,024 tokens · Measured | 0 / 4 | 1 |
| 1,024 tokens · Measured · Seed 127 | 0 / 4 | 0 |
| 1,024 tokens · Measured · Seed 293 | 0 / 4 | 1 |
| 1,024 tokens · ParticleGAN · Seed 293 | 0 / 4 | 0 |
| 8,192 tokens · Compressed · Seed 127 | 0 / 4 | 1 |
| 8,192 tokens · ParticleGAN · Seed 293 | 0 / 4 | 1 |
| 8,192 tokens · ParticleGAN · Seed 61 | 0 / 4 | 1 |
| CellGemma change with Compressed change | 0 / 4 | 1 |
| CellGemma change with Measured change | 0 / 4 | 1 |
| CellGemma change with ParticleGAN v21 | 0 / 4 | 1 |
| Compressed change | 0 / 4 | 1 |
| Enrollment | 0 / 4 | 0 |
| Even points · ParticleGAN | 0 / 4 | 0 |
| Joint v17 | 0 / 4 | 1 |
| Measured change | 0 / 4 | 1 |
| Other indications | 0 / 4 | 3 |
| ParticleGAN v21 | 0 / 4 | 2 |
| Reference abundance | 0 / 4 | 2 |
| Separate v17 | 0 / 4 | 2 |
| Signed presence · Compressed | 0 / 4 | 2 |
| Signed presence · Compressed · Seed 293 | 0 / 4 | 1 |
| Signed presence · Compressed · Seed 61 | 0 / 4 | 2 |
| Signed presence · Measured | 0 / 4 | 2 |
| Signed presence · Measured · Mean vector | 0 / 4 | 3 |
| Signed presence · Measured · Seed 127 | 0 / 4 | 2 |
| Signed presence · Measured · Seed 293 | 0 / 4 | 2 |
| Signed presence · Measured · Seed 61 | 0 / 4 | 1 |
| Signed presence · ParticleGAN | 0 / 4 | 1 |
| Signed presence · ParticleGAN · Mean vector | 0 / 4 | 1 |
| Signed presence · ParticleGAN · Seed 127 | 0 / 4 | 2 |
| Signed presence · ParticleGAN · Seed 293 | 0 / 4 | 2 |
| Subtract reference · Compressed | 0 / 4 | 2 |
| Subtract reference · Measured | 0 / 4 | 1 |
| Subtract reference · ParticleGAN | 0 / 4 | 1 |

### Can four inputs help ParticleGAN choose what to measure?

Thioflavin T inhibition and inactive optical control. We proposed combinations in four directions learned inside the training set. Each control had the same budget. Each method chose five compounds in each group of held-out families. [Source](research/treatment/current_v17/DIRECTIONS_PLAN.md) · [Registered lists](research/rounds/2026-12-21-directions/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Local directions | 13 / 20 | 7 |
| Untrained directions | 13 / 20 | 7 |
| Four directions | 12 / 20 | 8 |
| Gaussian directions | 12 / 20 | 8 |
| Joint Full forest | 12 / 20 | 7 |
| Local | 12 / 20 | 8 |
| Covariance | 11 / 20 | 9 |
| First four-direction round | 11 / 20 | 8 |
| First logistic | 11 / 20 | 6 |
| Fixed examples | 11 / 20 | 9 |
| Fresh | 11 / 20 | 9 |
| Minimum Full forest | 11 / 20 | 7 |
| ParticleGAN | 11 / 20 | 9 |
| ParticleGAN 0.19.1 | 11 / 20 | 9 |
| Previous component search | 11 / 20 | 9 |
| Product Full forest | 11 / 20 | 9 |
| Round 1 | 11 / 20 | 9 |
| Starting winner | 11 / 20 | 8 |
| Forest | 10 / 20 | 9 |
| Stack logistic | 10 / 20 | 9 |
| Earlier ParticleGAN | 9 / 20 | 9 |
| Shuffled | 4 / 20 | 9 |
| Shuffled directions | 4 / 20 | 9 |

### Alzheimer’s · extending the search · all compounds

Both tau checks with cell energy preserved at 5 µM Retrospective. Hold out whole chemical families. Compare five picks on exactly the same drugs. [Source](research/treatment/current_v17/EXPANDED_PLAN.md) · [Registered lists](research/rounds/2026-12-21-expanded-all/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Chemistry | 1 / 5 | 0 |
| Three neighbors | 1 / 5 | 0 |
| Chemistry estimates only | 0 / 5 | 0 |
| Chemistry fill | 0 / 5 | 0 |
| Estimates only | 0 / 5 | 0 |
| Forward | 0 / 5 | 0 |
| Forward + chemistry estimates only | 0 / 5 | 0 |
| Forward + chemistry fill | 0 / 5 | 0 |
| Forward + estimates only | 0 / 5 | 0 |
| Forward + first layer | 0 / 5 | 0 |
| Forward + hidden | 0 / 5 | 0 |
| Forward + hidden · compressed tissue | 0 / 5 | 0 |
| Forward + hidden · measured tissue | 0 / 5 | 0 |
| Forward + landmarks | 0 / 5 | 0 |
| Forward + opposite | 0 / 5 | 0 |
| Forward + output | 0 / 5 | 0 |
| Forward + shuffled | 0 / 5 | 0 |
| Hidden | 0 / 5 | 0 |
| Opposite | 0 / 5 | 0 |

### Alzheimer’s · extending the search · compounds with measured RNA

Both tau checks with cell energy preserved at 5 µM Retrospective. Hold out whole chemical families. Compare five picks on exactly the same drugs. [Source](research/treatment/current_v17/EXPANDED_PLAN.md) · [Registered lists](research/rounds/2026-12-21-expanded-near/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Chemistry | 1 / 5 | 0 |
| Forward | 1 / 5 | 0 |
| Chemistry estimates only | 0 / 5 | 0 |
| Earlier combination | 0 / 5 | 0 |
| Estimates only | 0 / 5 | 0 |
| Forward + chemistry estimates only | 0 / 5 | 0 |
| Forward + estimates only | 0 / 5 | 0 |
| Forward + first layer | 0 / 5 | 0 |
| Forward + hidden | 0 / 5 | 0 |
| Forward + hidden · compressed tissue | 0 / 5 | 0 |
| Forward + hidden · measured tissue | 0 / 5 | 0 |
| Forward + landmarks | 0 / 5 | 0 |
| Forward + opposite | 0 / 5 | 0 |
| Forward + output | 0 / 5 | 0 |
| Forward + shuffled | 0 / 5 | 0 |
| Hidden | 0 / 5 | 0 |
| Opposite | 0 / 5 | 0 |
| Three neighbors | 0 / 5 | 0 |

### Alzheimer’s · reverse drug search · daily

Nominal superiority in daily abilities. A test of ranking only. Larger effects, harms and replication are separate. Retrospective. Same compounds and slots for each ranking, frozen before grading. [Source](research/treatment/current_v17/INVERSE_PLAN.md) · [Registered lists](research/rounds/2026-12-21-inverse-daily/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Blank | 1 / 4 | 1 |
| Combined | 1 / 4 | 2 |
| Combined unscaled | 1 / 4 | 1 |
| Combined · measured | 1 / 4 | 2 |
| Combined · projected average | 1 / 4 | 1 |
| Enrollment | 1 / 4 | 0 |
| Forward | 1 / 4 | 2 |
| Forward · measured | 1 / 4 | 2 |
| Forward · projected average | 1 / 4 | 1 |
| Reverse · measured | 1 / 4 | 2 |
| Difference | 0 / 4 | 2 |
| Opposite | 0 / 4 | 2 |
| Reverse | 0 / 4 | 3 |
| Reverse · projected average | 0 / 4 | 3 |
| Unscaled | 0 / 4 | 3 |

### Alzheimer’s · reverse drug search · lab

Both tau checks with cell energy preserved at 5 µM Retrospective. Same compounds and slots for each ranking, frozen before grading. [Source](research/treatment/current_v17/INVERSE_PLAN.md) · [Registered lists](research/rounds/2026-12-21-inverse-lab/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Chemistry | 1 / 5 | 0 |
| Forward | 1 / 5 | 0 |
| Forward · measured | 1 / 5 | 0 |
| Forward · projected average | 1 / 5 | 0 |
| Three neighbors | 1 / 5 | 0 |
| Blank | 0 / 5 | 0 |
| Combined | 0 / 5 | 0 |
| Combined unscaled | 0 / 5 | 0 |
| Combined · measured | 0 / 5 | 0 |
| Combined · projected average | 0 / 5 | 0 |
| Difference | 0 / 5 | 0 |
| Opposite | 0 / 5 | 0 |
| Reverse | 0 / 5 | 0 |
| Reverse · measured | 0 / 5 | 0 |
| Reverse · projected average | 0 / 5 | 0 |
| Unscaled | 0 / 5 | 0 |

### Alzheimer’s · reverse drug search · rna

A positive mean direct brain RNA score at both concentrations. Retrospective. Same compounds and slots for each ranking, frozen before grading. [Source](research/treatment/current_v17/INVERSE_PLAN.md) · [Registered lists](research/rounds/2026-12-21-inverse-rna/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Blank | 4 / 10 | 0 |
| Chemistry | 4 / 10 | 0 |
| Forward | 4 / 10 | 0 |
| Forward · measured | 4 / 10 | 0 |
| Forward · projected average | 4 / 10 | 0 |
| Three neighbors | 4 / 10 | 0 |
| Combined · projected average | 3 / 10 | 0 |
| Reverse | 3 / 10 | 0 |
| Reverse · measured | 3 / 10 | 0 |
| Reverse · projected average | 3 / 10 | 0 |
| Combined | 2 / 10 | 0 |
| Combined · measured | 2 / 10 | 0 |
| Difference | 2 / 10 | 0 |
| Opposite | 1 / 10 | 0 |

### Which three of nine small molecules merit a closer look at serious event reports?

Fewer serious reports coded “Dementia Alzheimer's type” in at least two informative trials, with a pooled upper 95% odds ratio limit below one. Retrospective. Trials for other conditions. Unknown includes absent or inconclusive reports. A flag only merits review. Target ties use alphabetical order. [Source](research/treatment/current_v17/METABOLIC_PLAN.md) · [Registered lists](research/rounds/2026-12-21-metabolic-molecule/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Alphabetical | 0 / 3 | 2 |
| Compressed target | 0 / 3 | 3 |
| Compressed · Both signs | 0 / 3 | 2 |
| Compressed · Even points | 0 / 3 | 2 |
| Compressed · First gene replay | 0 / 3 | 3 |
| Compressed · Negative only | 0 / 3 | 2 |
| Compressed · Odd points | 0 / 3 | 2 |
| Compressed · Positive only | 0 / 3 | 3 |
| Compressed · Subtract reference | 0 / 3 | 3 |
| Measured target | 0 / 3 | 3 |
| Measured · Both signs | 0 / 3 | 2 |
| Measured · Even points | 0 / 3 | 2 |
| Measured · First gene replay | 0 / 3 | 3 |
| Measured · Negative only | 0 / 3 | 2 |
| Measured · Odd points | 0 / 3 | 2 |
| Measured · Positive only | 0 / 3 | 3 |
| Measured · Subtract reference | 0 / 3 | 3 |
| Number of drugs | 0 / 3 | 3 |
| Other indications | 0 / 3 | 3 |
| ParticleGAN target | 0 / 3 | 3 |
| ParticleGAN · Both signs | 0 / 3 | 2 |
| ParticleGAN · Even points | 0 / 3 | 2 |
| ParticleGAN · First gene replay | 0 / 3 | 3 |
| ParticleGAN · Negative only | 0 / 3 | 2 |
| ParticleGAN · Odd points | 0 / 3 | 2 |
| ParticleGAN · Positive only | 0 / 3 | 3 |
| ParticleGAN · Subtract reference | 0 / 3 | 2 |
| Reference target activity | 0 / 3 | 3 |
| Study size | 0 / 3 | 2 |

### Which three of all 15 medicines merit a closer look at serious event reports?

Fewer serious reports coded “Dementia Alzheimer's type” in at least two informative trials, with a pooled upper 95% odds ratio limit below one. Retrospective. Trials for other conditions. Unknown includes absent or inconclusive reports. A flag only merits review. Target ties use alphabetical order. [Source](research/treatment/current_v17/METABOLIC_PLAN.md) · [Registered lists](research/rounds/2026-12-21-metabolic-target/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Alphabetical | 0 / 3 | 2 |
| Compressed target | 0 / 3 | 3 |
| Measured target | 0 / 3 | 3 |
| Number of drugs | 0 / 3 | 3 |
| Other indications | 0 / 3 | 1 |
| ParticleGAN target | 0 / 3 | 3 |
| Reference target activity | 0 / 3 | 3 |
| Study size | 0 / 3 | 1 |

### Equivalent notation · Daily abilities · molecule ranking

Nominal superiority in daily abilities. A test of ranking only. Larger effects, harms and replication are separate. Sensitivity on existing outcomes. Same parents and budget. Three input strings are still one drug. The mean combines prediction vectors before scoring. [Source](research/treatment/current_v17/NOTATION_PLAN.md) · [Registered lists](research/rounds/2026-12-21-notation-daily/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Compressed · Both signs · A and B | 2 / 4 | 1 |
| Compressed · Both signs · Canonical and B | 2 / 4 | 1 |
| Compressed · Both signs · Mean of three | 2 / 4 | 1 |
| Compressed · Both signs · Rewrite B | 2 / 4 | 1 |
| Compressed · Negative only · A and B | 2 / 4 | 1 |
| Compressed · Negative only · Worst rank | 2 / 4 | 1 |
| Measured · Both signs · A and B | 2 / 4 | 1 |
| Measured · Both signs · Canonical and B | 2 / 4 | 0 |
| Measured · Negative only · Worst rank | 2 / 4 | 0 |
| ParticleGAN · Both signs · A and B | 2 / 4 | 0 |
| ParticleGAN · Both signs · Canonical and A | 2 / 4 | 1 |
| ParticleGAN · Both signs · Canonical and B | 2 / 4 | 1 |
| ParticleGAN · Both signs · Mean of three | 2 / 4 | 1 |
| ParticleGAN · Both signs · Rewrite B | 2 / 4 | 1 |
| ParticleGAN · Both signs · Worst rank | 2 / 4 | 0 |
| ParticleGAN · Negative only · Mean of three | 2 / 4 | 1 |
| ParticleGAN · Negative only · Rewrite A | 2 / 4 | 0 |
| ParticleGAN · Negative only · Worst rank | 2 / 4 | 1 |
| Compressed · Both signs · Canonical | 1 / 4 | 2 |
| Compressed · Both signs · Canonical and A | 1 / 4 | 2 |
| Compressed · Both signs · Rewrite A | 1 / 4 | 1 |
| Compressed · Both signs · Worst rank | 1 / 4 | 1 |
| Compressed · Negative only · Canonical | 1 / 4 | 1 |
| Compressed · Negative only · Canonical and A | 1 / 4 | 1 |
| Compressed · Negative only · Canonical and B | 1 / 4 | 2 |
| Compressed · Negative only · Mean of three | 1 / 4 | 1 |
| Compressed · Negative only · Rewrite A | 1 / 4 | 1 |
| Compressed · Positive only · Canonical | 1 / 4 | 0 |
| Compressed · Subtract reference · A and B | 1 / 4 | 1 |
| Compressed · Subtract reference · Mean of three | 1 / 4 | 1 |
| Compressed · Subtract reference · Rewrite A | 1 / 4 | 1 |
| Compressed · Subtract reference · Worst rank | 1 / 4 | 1 |
| Measured · Both signs · Canonical | 1 / 4 | 1 |
| Measured · Both signs · Canonical and A | 1 / 4 | 1 |
| Measured · Both signs · Mean of three | 1 / 4 | 1 |
| Measured · Both signs · Rewrite A | 1 / 4 | 1 |
| Measured · Both signs · Rewrite B | 1 / 4 | 2 |
| Measured · Both signs · Worst rank | 1 / 4 | 1 |
| Measured · Negative only · Canonical | 1 / 4 | 1 |
| Measured · Negative only · Canonical and A | 1 / 4 | 1 |
| Measured · Negative only · Canonical and B | 1 / 4 | 1 |
| Measured · Negative only · Mean of three | 1 / 4 | 1 |
| Measured · Negative only · Rewrite A | 1 / 4 | 1 |
| Measured · Subtract reference · A and B | 1 / 4 | 0 |
| Measured · Subtract reference · Mean of three | 1 / 4 | 0 |
| Measured · Subtract reference · Rewrite A | 1 / 4 | 0 |
| Measured · Subtract reference · Worst rank | 1 / 4 | 0 |
| ParticleGAN · Both signs · Canonical | 1 / 4 | 2 |
| ParticleGAN · Both signs · Rewrite A | 1 / 4 | 1 |
| ParticleGAN · Negative only · A and B | 1 / 4 | 1 |
| ParticleGAN · Negative only · Canonical | 1 / 4 | 1 |
| ParticleGAN · Negative only · Canonical and A | 1 / 4 | 2 |
| ParticleGAN · Negative only · Canonical and B | 1 / 4 | 1 |
| ParticleGAN · Negative only · Rewrite B | 1 / 4 | 1 |
| ParticleGAN · Positive only · Mean of three | 1 / 4 | 1 |
| ParticleGAN · Positive only · Worst rank | 1 / 4 | 1 |
| ParticleGAN · Subtract reference · A and B | 1 / 4 | 1 |
| ParticleGAN · Subtract reference · Canonical and A | 1 / 4 | 0 |
| ParticleGAN · Subtract reference · Canonical and B | 1 / 4 | 1 |
| ParticleGAN · Subtract reference · Mean of three | 1 / 4 | 1 |
| ParticleGAN · Subtract reference · Rewrite A | 1 / 4 | 1 |
| ParticleGAN · Subtract reference · Rewrite B | 1 / 4 | 1 |
| ParticleGAN · Subtract reference · Worst rank | 1 / 4 | 0 |
| Study size | 1 / 4 | 0 |
| Compressed · Negative only · Rewrite B | 0 / 4 | 2 |
| Compressed · Positive only · A and B | 0 / 4 | 2 |
| Compressed · Positive only · Canonical and A | 0 / 4 | 1 |
| Compressed · Positive only · Canonical and B | 0 / 4 | 1 |
| Compressed · Positive only · Mean of three | 0 / 4 | 1 |
| Compressed · Positive only · Rewrite A | 0 / 4 | 2 |
| Compressed · Positive only · Rewrite B | 0 / 4 | 2 |
| Compressed · Positive only · Worst rank | 0 / 4 | 2 |
| Compressed · Subtract reference · Canonical | 0 / 4 | 0 |
| Compressed · Subtract reference · Canonical and A | 0 / 4 | 1 |
| Compressed · Subtract reference · Canonical and B | 0 / 4 | 2 |
| Compressed · Subtract reference · Rewrite B | 0 / 4 | 3 |
| Measured · Negative only · A and B | 0 / 4 | 2 |
| Measured · Negative only · Rewrite B | 0 / 4 | 2 |
| Measured · Positive only · A and B | 0 / 4 | 1 |
| Measured · Positive only · Canonical | 0 / 4 | 1 |
| Measured · Positive only · Canonical and A | 0 / 4 | 0 |
| Measured · Positive only · Canonical and B | 0 / 4 | 2 |
| Measured · Positive only · Mean of three | 0 / 4 | 1 |
| Measured · Positive only · Rewrite A | 0 / 4 | 0 |
| Measured · Positive only · Rewrite B | 0 / 4 | 2 |
| Measured · Positive only · Worst rank | 0 / 4 | 1 |
| Measured · Subtract reference · Canonical | 0 / 4 | 0 |
| Measured · Subtract reference · Canonical and A | 0 / 4 | 0 |
| Measured · Subtract reference · Canonical and B | 0 / 4 | 0 |
| Measured · Subtract reference · Rewrite B | 0 / 4 | 1 |
| ParticleGAN · Positive only · A and B | 0 / 4 | 2 |
| ParticleGAN · Positive only · Canonical | 0 / 4 | 0 |
| ParticleGAN · Positive only · Canonical and A | 0 / 4 | 1 |
| ParticleGAN · Positive only · Canonical and B | 0 / 4 | 1 |
| ParticleGAN · Positive only · Rewrite A | 0 / 4 | 2 |
| ParticleGAN · Positive only · Rewrite B | 0 / 4 | 1 |
| ParticleGAN · Subtract reference · Canonical | 0 / 4 | 1 |

### Equivalent notation · Additional placebo comparisons · CellGemma and molecule

Favorable estimate on one specified primary measure with a two-sided P below 0.05 or a 95% interval excluding no effect. Sensitivity on existing outcomes. Same parents and budget. Three input strings are still one drug. The mean combines prediction vectors before scoring. [Source](research/treatment/current_v17/NOTATION_PLAN.md) · [Registered lists](research/rounds/2026-12-21-notation-primary/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Compressed · Both signs · A and B | 1 / 4 | 1 |
| Compressed · Both signs · Canonical | 1 / 4 | 0 |
| Compressed · Both signs · Canonical and A | 1 / 4 | 0 |
| Compressed · Both signs · Canonical and B | 1 / 4 | 0 |
| Compressed · Both signs · Mean of three | 1 / 4 | 0 |
| Compressed · Both signs · Rewrite A | 1 / 4 | 1 |
| Compressed · Both signs · Rewrite B | 1 / 4 | 1 |
| Compressed · Both signs · Worst rank | 1 / 4 | 0 |
| Compressed · Negative only · A and B | 1 / 4 | 1 |
| Compressed · Negative only · Canonical | 1 / 4 | 0 |
| Compressed · Negative only · Canonical and A | 1 / 4 | 0 |
| Compressed · Negative only · Canonical and B | 1 / 4 | 0 |
| Compressed · Negative only · Mean of three | 1 / 4 | 0 |
| Compressed · Negative only · Rewrite A | 1 / 4 | 0 |
| Compressed · Negative only · Rewrite B | 1 / 4 | 2 |
| Compressed · Negative only · Worst rank | 1 / 4 | 1 |
| Compressed · Positive only · Canonical | 1 / 4 | 0 |
| Compressed · Positive only · Canonical and A | 1 / 4 | 1 |
| Compressed · Positive only · Canonical and B | 1 / 4 | 1 |
| Compressed · Positive only · Mean of three | 1 / 4 | 1 |
| Compressed · Positive only · Worst rank | 1 / 4 | 1 |
| Measured · Both signs · A and B | 1 / 4 | 1 |
| Measured · Both signs · Canonical | 1 / 4 | 0 |
| Measured · Both signs · Canonical and A | 1 / 4 | 0 |
| Measured · Both signs · Canonical and B | 1 / 4 | 0 |
| Measured · Both signs · Mean of three | 1 / 4 | 0 |
| Measured · Both signs · Rewrite A | 1 / 4 | 1 |
| Measured · Both signs · Rewrite B | 1 / 4 | 2 |
| Measured · Both signs · Worst rank | 1 / 4 | 0 |
| Measured · Negative only · A and B | 1 / 4 | 0 |
| Measured · Negative only · Canonical | 1 / 4 | 0 |
| Measured · Negative only · Canonical and A | 1 / 4 | 0 |
| Measured · Negative only · Canonical and B | 1 / 4 | 0 |
| Measured · Negative only · Mean of three | 1 / 4 | 0 |
| Measured · Negative only · Rewrite A | 1 / 4 | 0 |
| Measured · Negative only · Rewrite B | 1 / 4 | 1 |
| Measured · Negative only · Worst rank | 1 / 4 | 0 |
| Measured · Positive only · Canonical | 1 / 4 | 0 |
| Measured · Positive only · Canonical and B | 1 / 4 | 0 |
| Measured · Positive only · Rewrite B | 1 / 4 | 0 |
| ParticleGAN · Both signs · A and B | 1 / 4 | 1 |
| ParticleGAN · Both signs · Canonical | 1 / 4 | 0 |
| ParticleGAN · Both signs · Canonical and A | 1 / 4 | 0 |
| ParticleGAN · Both signs · Canonical and B | 1 / 4 | 0 |
| ParticleGAN · Both signs · Mean of three | 1 / 4 | 0 |
| ParticleGAN · Both signs · Rewrite A | 1 / 4 | 1 |
| ParticleGAN · Both signs · Rewrite B | 1 / 4 | 1 |
| ParticleGAN · Both signs · Worst rank | 1 / 4 | 0 |
| ParticleGAN · Negative only · A and B | 1 / 4 | 1 |
| ParticleGAN · Negative only · Canonical | 1 / 4 | 0 |
| ParticleGAN · Negative only · Canonical and A | 1 / 4 | 0 |
| ParticleGAN · Negative only · Canonical and B | 1 / 4 | 0 |
| ParticleGAN · Negative only · Mean of three | 1 / 4 | 0 |
| ParticleGAN · Negative only · Rewrite A | 1 / 4 | 0 |
| ParticleGAN · Negative only · Rewrite B | 1 / 4 | 1 |
| ParticleGAN · Negative only · Worst rank | 1 / 4 | 1 |
| ParticleGAN · Positive only · Canonical | 1 / 4 | 0 |
| ParticleGAN · Positive only · Canonical and A | 1 / 4 | 1 |
| ParticleGAN · Positive only · Canonical and B | 1 / 4 | 0 |
| ParticleGAN · Positive only · Mean of three | 1 / 4 | 1 |
| ParticleGAN · Positive only · Worst rank | 1 / 4 | 1 |
| ParticleGAN · Subtract reference · Rewrite A | 1 / 4 | 1 |
| Compressed · Positive only · A and B | 0 / 4 | 2 |
| Compressed · Positive only · Rewrite A | 0 / 4 | 2 |
| Compressed · Positive only · Rewrite B | 0 / 4 | 2 |
| Compressed · Subtract reference · A and B | 0 / 4 | 2 |
| Compressed · Subtract reference · Canonical | 0 / 4 | 2 |
| Compressed · Subtract reference · Canonical and A | 0 / 4 | 2 |
| Compressed · Subtract reference · Canonical and B | 0 / 4 | 1 |
| Compressed · Subtract reference · Mean of three | 0 / 4 | 1 |
| Compressed · Subtract reference · Rewrite A | 0 / 4 | 1 |
| Compressed · Subtract reference · Rewrite B | 0 / 4 | 0 |
| Compressed · Subtract reference · Worst rank | 0 / 4 | 1 |
| Measured · Positive only · A and B | 0 / 4 | 1 |
| Measured · Positive only · Canonical and A | 0 / 4 | 1 |
| Measured · Positive only · Mean of three | 0 / 4 | 1 |
| Measured · Positive only · Rewrite A | 0 / 4 | 1 |
| Measured · Positive only · Worst rank | 0 / 4 | 1 |
| Measured · Subtract reference · A and B | 0 / 4 | 1 |
| Measured · Subtract reference · Canonical | 0 / 4 | 1 |
| Measured · Subtract reference · Canonical and A | 0 / 4 | 1 |
| Measured · Subtract reference · Canonical and B | 0 / 4 | 0 |
| Measured · Subtract reference · Mean of three | 0 / 4 | 1 |
| Measured · Subtract reference · Rewrite A | 0 / 4 | 1 |
| Measured · Subtract reference · Rewrite B | 0 / 4 | 0 |
| Measured · Subtract reference · Worst rank | 0 / 4 | 2 |
| ParticleGAN · Positive only · A and B | 0 / 4 | 2 |
| ParticleGAN · Positive only · Rewrite A | 0 / 4 | 2 |
| ParticleGAN · Positive only · Rewrite B | 0 / 4 | 2 |
| ParticleGAN · Subtract reference · A and B | 0 / 4 | 1 |
| ParticleGAN · Subtract reference · Canonical | 0 / 4 | 1 |
| ParticleGAN · Subtract reference · Canonical and A | 0 / 4 | 1 |
| ParticleGAN · Subtract reference · Canonical and B | 0 / 4 | 1 |
| ParticleGAN · Subtract reference · Mean of three | 0 / 4 | 2 |
| ParticleGAN · Subtract reference · Rewrite B | 0 / 4 | 0 |
| ParticleGAN · Subtract reference · Worst rank | 0 / 4 | 2 |
| Study size | 0 / 4 | 0 |

### Which drug would we check for better memory retention?

A clear difference in final 12-month memory retention in CALIBREX that survives the missing-outcome check. Retrospective. One slot from two existing blood pressure medicines. Study results were already public. This measures retention on a word test, not Alzheimer’s prevention. [Source](research/treatment/current_v17/MEMORY_PRESSURE_PLAN.md) · [Registered lists](research/rounds/2026-12-21-pressure-memory/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Compressed · Both signs | 0 / 1 | 1 |
| Compressed · Even points | 0 / 1 | 1 |
| Compressed · First gene replay | 0 / 1 | 1 |
| Compressed · Negative only | 0 / 1 | 1 |
| Compressed · Odd points | 0 / 1 | 1 |
| Compressed · Positive only | 0 / 1 | 1 |
| Compressed · Subtract reference | 0 / 1 | 1 |
| Measured · Both signs | 0 / 1 | 1 |
| Measured · Even points | 0 / 1 | 1 |
| Measured · First gene replay | 0 / 1 | 1 |
| Measured · Negative only | 0 / 1 | 1 |
| Measured · Odd points | 0 / 1 | 1 |
| Measured · Positive only | 0 / 1 | 1 |
| Measured · Subtract reference | 0 / 1 | 1 |
| ParticleGAN · Both signs | 0 / 1 | 1 |
| ParticleGAN · Even points | 0 / 1 | 1 |
| ParticleGAN · First gene replay | 0 / 1 | 1 |
| ParticleGAN · Negative only | 0 / 1 | 1 |
| ParticleGAN · Odd points | 0 / 1 | 1 |
| ParticleGAN · Positive only | 0 / 1 | 1 |
| ParticleGAN · Subtract reference | 0 / 1 | 1 |
| Pilot preference | 0 / 1 | 1 |

### Which five compounds would we pick if medicines had their own slots?

Thioflavin T inhibition and inactive optical control. Retrospective. We reserved every candidate family across all groups and compared five choices per rule. Clinical and historical database matches can include experimental or withdrawn compounds. The smaller product subset and earlier search are reported separately. [Source](research/treatment/current_v17/PRIOR_USE_PLAN.md) · [Registered lists](research/rounds/2026-12-21-prior-use/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Deposited score | 1 / 5 | 2 |
| Joint Full forest | 1 / 5 | 3 |
| Joint Full logistic | 1 / 5 | 3 |
| Local | 1 / 5 | 3 |
| Minimum Full forest | 1 / 5 | 3 |
| Product Full forest | 1 / 5 | 3 |
| Raw Average Full forest | 1 / 5 | 3 |
| Raw Joint Full forest | 1 / 5 | 3 |
| Raw Joint Full logistic | 1 / 5 | 3 |
| Raw Minimum Full forest | 1 / 5 | 3 |
| Raw Product Full forest | 1 / 5 | 3 |
| Covariance | 0 / 5 | 4 |
| Equal vote | 0 / 5 | 4 |
| Example mean | 0 / 5 | 4 |
| Fixed examples | 0 / 5 | 4 |
| Fresh | 0 / 5 | 4 |
| Joint First boosting | 0 / 5 | 4 |
| Joint First forest | 0 / 5 | 3 |
| Joint First logistic | 0 / 5 | 4 |
| Minimum First boosting | 0 / 5 | 4 |
| Minimum First forest | 0 / 5 | 4 |
| Minimum First logistic | 0 / 5 | 4 |
| Minimum Full logistic | 0 / 5 | 4 |
| ParticleGAN | 0 / 5 | 4 |
| Product First boosting | 0 / 5 | 4 |
| Product First forest | 0 / 5 | 3 |
| Product First logistic | 0 / 5 | 4 |
| Product Full logistic | 0 / 5 | 4 |
| Product consensus | 0 / 5 | 3 |
| Raw Average First boosting | 0 / 5 | 4 |
| Raw Average First forest | 0 / 5 | 3 |
| Raw Average First logistic | 0 / 5 | 4 |
| Raw Average Full logistic | 0 / 5 | 4 |
| Raw Joint First boosting | 0 / 5 | 4 |
| Raw Joint First forest | 0 / 5 | 3 |
| Raw Joint First logistic | 0 / 5 | 4 |
| Raw Minimum First boosting | 0 / 5 | 4 |
| Raw Minimum First forest | 0 / 5 | 4 |
| Raw Minimum First logistic | 0 / 5 | 4 |
| Raw Minimum Full logistic | 0 / 5 | 4 |
| Raw Product First boosting | 0 / 5 | 4 |
| Raw Product First forest | 0 / 5 | 3 |
| Raw Product First logistic | 0 / 5 | 4 |
| Raw Product Full logistic | 0 / 5 | 4 |
| Raw Product consensus | 0 / 5 | 3 |
| Round 1 | 0 / 5 | 4 |
| Shuffled | 0 / 5 | 4 |
| Starting winner | 0 / 5 | 4 |

### Does ParticleGAN 0.19.1 change which compounds we would test?

Thioflavin T inhibition and inactive optical control. We repeated the same four-round search and varied when the calculation switched precision. Shuffled controls break the training association. The same measurements are reused. [Source](research/treatment/current_v17/RIDGE_PLAN.md) · [Registered lists](research/rounds/2026-12-21-ridge/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Joint Full forest | 12 / 20 | 7 |
| Earlier precision switch | 11 / 20 | 9 |
| First logistic | 11 / 20 | 6 |
| Minimum Full forest | 11 / 20 | 7 |
| ParticleGAN | 11 / 20 | 9 |
| ParticleGAN 0.19.1 | 11 / 20 | 9 |
| Precision fixed examples | 11 / 20 | 9 |
| Precision repair | 11 / 20 | 9 |
| Starting winner | 11 / 20 | 8 |
| Forest | 10 / 20 | 9 |
| Stack logistic | 10 / 20 | 9 |
| Earlier precision switch shuffled | 4 / 20 | 9 |
| ParticleGAN 0.19.1 shuffled | 4 / 20 | 9 |

### Structure of neurons with and without microglia

Dendrites and synapses both protected at 12.5 µM with no adverse axon or available neuron signal, in both cultures. Retrospective, 52 compounds and five slots. All chemical training families related to the test compounds were removed. No patient outcomes here. [Source](research/treatment/current_v17/SYNAPSE_PLAN.md) · [Registered lists](research/rounds/2026-12-21-synapse-bassil/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Amyloid and survival neighbors | 0 / 5 | 3 |
| Chemistry + Compressed · CellGemma | 0 / 5 | 5 |
| Chemistry + Compressed · Reference removed | 0 / 5 | 3 |
| Chemistry + Measured · CellGemma | 0 / 5 | 4 |
| Chemistry + Measured · Reference removed | 0 / 5 | 3 |
| Chemistry + ParticleGAN · CellGemma | 0 / 5 | 5 |
| Chemistry + ParticleGAN · Reference removed | 0 / 5 | 4 |
| Chemistry alone | 0 / 5 | 3 |
| Compressed · CellGemma | 0 / 5 | 4 |
| Compressed · Reference removed | 0 / 5 | 4 |
| Lower molecular weight | 0 / 5 | 4 |
| Measured · CellGemma | 0 / 5 | 4 |
| Measured · Reference removed | 0 / 5 | 4 |
| ParticleGAN · CellGemma | 0 / 5 | 4 |
| ParticleGAN · Reference removed | 0 / 5 | 5 |
| Tau and ATP neighbors | 0 / 5 | 4 |
| Tau and ATP network | 0 / 5 | 4 |

### Three measures in a separate disease model

Day-30 cell markers and impedance in Sanfilippo syndrome type A. Each score must be at least 0.25 and positive in each half. Retrospective, 52 compounds and five slots. All chemical training families related to the test compounds were removed. No patient outcomes here. [Source](research/treatment/current_v17/SYNAPSE_PLAN.md) · [Registered lists](research/rounds/2026-12-21-synapse-greenberg/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Amyloid and survival neighbors | 1 / 5 | 0 |
| Compressed · CellGemma | 1 / 5 | 1 |
| Lower molecular weight | 1 / 5 | 1 |
| Measured · CellGemma | 1 / 5 | 1 |
| Measured · Reference removed | 1 / 5 | 0 |
| ParticleGAN · CellGemma | 1 / 5 | 1 |
| ParticleGAN · Reference removed | 1 / 5 | 1 |
| Chemistry + Compressed · CellGemma | 0 / 5 | 0 |
| Chemistry + Compressed · Reference removed | 0 / 5 | 0 |
| Chemistry + Measured · CellGemma | 0 / 5 | 0 |
| Chemistry + Measured · Reference removed | 0 / 5 | 0 |
| Chemistry + ParticleGAN · CellGemma | 0 / 5 | 0 |
| Chemistry + ParticleGAN · Reference removed | 0 / 5 | 0 |
| Chemistry alone | 0 / 5 | 0 |
| Compressed · Reference removed | 0 / 5 | 1 |
| Tau and ATP neighbors | 0 / 5 | 0 |
| Tau and ATP network | 0 / 5 | 0 |

### Which add-on helped people keep daily skills in TEAM-AD?

At least two points less loss than placebo in daily activities, a 95% interval above zero and adjusted P below .05. One choice from two known treatments on background therapy. Retrospective. The trial tested a synthetic vitamin E mixture. We averaged eight structures for the model. [Source](research/treatment/current_v17/VITAMIN_PLAN.md) · [Registered lists](research/rounds/2026-12-21-vitamin-e/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Compressed · Both signs | 1 / 1 | 0 |
| Compressed · Even points | 1 / 1 | 0 |
| Compressed · Negative only | 1 / 1 | 0 |
| Compressed · Odd points | 1 / 1 | 0 |
| Measured · Both signs | 1 / 1 | 0 |
| Measured · Even points | 1 / 1 | 0 |
| Measured · Negative only | 1 / 1 | 0 |
| Measured · Odd points | 1 / 1 | 0 |
| ParticleGAN · Both signs | 1 / 1 | 0 |
| ParticleGAN · Even points | 1 / 1 | 0 |
| ParticleGAN · Negative only | 1 / 1 | 0 |
| ParticleGAN · Odd points | 1 / 1 | 0 |
| Compressed · First gene replay | 0 / 1 | 0 |
| Compressed · Positive only | 0 / 1 | 0 |
| Compressed · Subtract reference | 0 / 1 | 0 |
| Existing use | 0 / 1 | 0 |
| Measured · First gene replay | 0 / 1 | 0 |
| Measured · Positive only | 0 / 1 | 0 |
| Measured · Subtract reference | 0 / 1 | 0 |
| ParticleGAN · First gene replay | 0 / 1 | 0 |
| ParticleGAN · Positive only | 0 / 1 | 0 |
| ParticleGAN · Subtract reference | 0 / 1 | 0 |

### Can other diseases help us rank drugs for daily skills in Alzheimer’s?

A reported favorable statistical comparison for daily skills in Alzheimer’s in the first eligible study. Larger benefits, repeat evidence and harms are separate checks. Retrospective. We chose 16 weights on the other two diseases. ParticleGAN tried to improve on 64 starting rules in 1,200 updates. The distance and precision changes are separate software checks. Incomplete at 1,200 updates with two seeds — ParticleGAN 0.19.1, Initial distance change. [Source](research/treatment/current_v17/RANK_TRANSFER_PLAN.md) · [Registered lists](research/rounds/2026-12-22-ranking-transfer/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| 8,192 tokens · generated tissue | 2 / 4 | 0 |
| 1,024 tokens · compressed tissue | 1 / 4 | 0 |
| 1,024 tokens · generated tissue | 1 / 4 | 0 |
| 1,024 tokens · measured tissue | 1 / 4 | 1 |
| 8,192 tokens · compressed tissue | 1 / 4 | 1 |
| 8,192 tokens · measured tissue | 1 / 4 | 1 |
| Best starting rule | 1 / 4 | 0 |
| Both changes | 1 / 4 | 1 |
| Both directions · compressed tissue | 1 / 4 | 2 |
| Both directions · generated tissue | 1 / 4 | 2 |
| Both directions · measured tissue | 1 / 4 | 1 |
| Equal weights | 1 / 4 | 0 |
| First position · compressed tissue | 1 / 4 | 0 |
| First position · generated tissue | 1 / 4 | 0 |
| First position · measured tissue | 1 / 4 | 1 |
| Precision change | 1 / 4 | 1 |
| Random proposals | 1 / 4 | 0 |
| Small changes to the best 24 | 1 / 4 | 0 |
| Trial size | 1 / 4 | 0 |
| Average difference | 0 / 4 | 2 |
| Average of the top 24 | 0 / 4 | 1 |
| First position minus reference on generated tissue | 0 / 4 | 0 |
| Ridge regression | 0 / 4 | 2 |
| Target · compressed tissue | 0 / 4 | 1 |
| Target · generated tissue | 0 / 4 | 1 |
| Target · measured tissue | 0 / 4 | 1 |

### Can a wider search improve our picks for daily skills in Alzheimer’s?

A favorable statistical comparison for daily skills in Alzheimer’s in the largest eligible study after the updated review. We check repeat results and harms separately. Retrospective. We gave ParticleGAN the same 24 examples under four settings. Only complete pairs at 1,200 updates on the published release appear here. The effect size and software checks are separate. At least one run stopped early for Alzheimer’s settings. [Source](research/treatment/current_v17/PREFERENCE_PLAN.md) · [Registered lists](research/rounds/2026-12-22-search-diversity/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| 8,192 tokens · generated tissue | 2 / 4 | 0 |
| 1,024 tokens · compressed tissue | 1 / 4 | 0 |
| 1,024 tokens · generated tissue | 1 / 4 | 0 |
| 1,024 tokens · measured tissue | 1 / 4 | 1 |
| 8,192 tokens · compressed tissue | 1 / 4 | 1 |
| 8,192 tokens · measured tissue | 1 / 4 | 0 |
| Alzheimer’s settings with bounded outputs | 1 / 4 | 1 |
| Best starting rule | 1 / 4 | 0 |
| Both directions · compressed tissue | 1 / 4 | 2 |
| Both directions · generated tissue | 1 / 4 | 2 |
| Both directions · measured tissue | 1 / 4 | 1 |
| Controller | 1 / 4 | 0 |
| Controller with linear outputs | 1 / 4 | 0 |
| Equal weights | 1 / 4 | 0 |
| First position · compressed tissue | 1 / 4 | 0 |
| First position · generated tissue | 1 / 4 | 0 |
| First position · measured tissue | 1 / 4 | 1 |
| Random proposals | 1 / 4 | 0 |
| Small changes to the best 24 | 1 / 4 | 0 |
| Trial size | 1 / 4 | 0 |
| Average difference | 0 / 4 | 2 |
| Average of the top 24 | 0 / 4 | 1 |
| First position minus reference on generated tissue | 0 / 4 | 0 |
| Ridge regression | 0 / 4 | 2 |
| Target · compressed tissue | 0 / 4 | 1 |
| Target · generated tissue | 0 / 4 | 1 |
| Target · measured tissue | 0 / 4 | 1 |

### Did population simulation identify more lab results for Alzheimer’s? Blood peak subset

Lower phosphorylated to total tau with preserved ATP in both neuron readings at 5 µM. Retrospective comparison of 12 listed medicines. The first lists used predicted RNA. The diagnostic lists used recorded drug RNA. The exposure subset uses an estimated blood peak. Tissue levels remain unknown. [Source](research/treatment/simulation/PLAN.md) · [Registered lists](research/rounds/2026-12-24-simulation-peak/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| ParticleGAN · predicted RNA | 0 / 3 | 0 |
| Observed mean · predicted RNA | 0 / 3 | 0 |
| Observed population · predicted RNA | 0 / 3 | 0 |
| Projected population · predicted RNA | 0 / 3 | 0 |
| ParticleGAN mean · predicted RNA | 0 / 3 | 0 |
| Three neighbors and observed mean · predicted RNA | 0 / 3 | 0 |
| Opposite step in ParticleGAN · predicted RNA | 0 / 3 | 0 |
| ParticleGAN · measured RNA | 0 / 3 | 0 |
| Observed mean · measured RNA | 0 / 3 | 0 |
| Observed population · measured RNA | 0 / 3 | 0 |
| Projected population · measured RNA | 0 / 3 | 0 |
| ParticleGAN mean · measured RNA | 0 / 3 | 0 |
| Opposite step in ParticleGAN · measured RNA | 0 / 3 | 0 |

### Did population simulation identify more lab results for Alzheimer’s?

Lower phosphorylated to total tau with preserved ATP in both neuron readings at 5 µM. Retrospective comparison of 136 listed medicines. The first lists used predicted RNA. The diagnostic lists used recorded drug RNA. [Source](research/treatment/simulation/PLAN.md) · [Registered lists](research/rounds/2026-12-24-simulation-screen/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| ParticleGAN · predicted RNA | 0 / 5 | 0 |
| Observed mean · predicted RNA | 0 / 5 | 0 |
| Observed population · predicted RNA | 0 / 5 | 0 |
| Projected population · predicted RNA | 0 / 5 | 0 |
| ParticleGAN mean · predicted RNA | 0 / 5 | 0 |
| Three neighbors and observed mean · predicted RNA | 0 / 5 | 0 |
| Opposite step in ParticleGAN · predicted RNA | 0 / 5 | 0 |
| ParticleGAN · measured RNA | 0 / 5 | 0 |
| Observed mean · measured RNA | 0 / 5 | 0 |
| Observed population · measured RNA | 0 / 5 | 0 |
| Projected population · measured RNA | 0 / 5 | 0 |
| ParticleGAN mean · measured RNA | 0 / 5 | 0 |
| Opposite step in ParticleGAN · measured RNA | 0 / 5 | 0 |

### Did gene activity point the same way at two concentrations for Alzheimer’s?

Agreement of the two drug responses with each other and with the external tissue reference. Retrospective. Pick three from 10 medicines using only the higher concentration. The other concentration and growth warnings were checked separately. [Source](research/treatment/simulation/LEVEL_PLAN.md) · [Registered lists](research/rounds/2026-12-24-simulation-two-levels/picks.json)

| Ranking method | Passed / picks | Unresolved |
| --- | ---: | ---: |
| Observed mean | 1 / 3 | 0 |
| Projected population | 1 / 3 | 0 |
| ParticleGAN | 0 / 3 | 0 |
| Opposite step in ParticleGAN | 0 / 3 | 0 |

<!-- end follow-ups -->

## Evidence and reproduction

### Did JEPA improve ParticleGAN?

**The frozen JEPA critic increased error by 10.49% compared with PCA.** We trained 70 ParticleGAN models on human brain cells, including 20 with JEPA. A simple average of the training donors predicted gene activity in held-out donors best.

[See all 70 fits and the treatment decision](https://difflabai.github.io/alz-perturb-gan/jepa.html) · [View the chart](docs/jepa.svg) · [Sources and limitations](research/treatment/evidence_update/README.md)

Run `python3 -B research/build.py --check` from the repository root to verify the scored round and report. The JSON includes each selected identity, outcome and input hash. [Machine-readable leaderboard](docs/leaderboard.json) · [Round adapter](research/round.py) · [How to score the next round](research/PROTOCOL.md#replay-or-open-a-round)

[Evidence and open decisions](STATUS.md#treatment-research) · [SEA-AD gene explorer](docs/microglia.html) · [NeuroKO benchmark](docs/neuroko-40k/index.html)
