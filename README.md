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

<!-- end overview -->

24 December 2026 · [Simulation and code](https://difflabai.github.io/alz-perturb-gan/simulation.html) · [All three studies](https://difflabai.github.io/copd-perturb-gan/findings.html) · [Full report](https://difflabai.github.io/alz-perturb-gan/) · [Look up a medicine](https://difflabai.github.io/alz-perturb-gan/#medicines) · [Study guide](STUDY_GUIDE.md)

<!-- treatment guide -->

## What else we checked

### A comparison with group averages

We selected three medicines using our ParticleGAN simulations and three using only the group averages. In a separate check against brain samples from 53 people, none of ParticleGAN’s picks matched the gene pattern at both levels. The group averages picked one match, lamotrigine. It scored 0.0503 at the higher level, just above the 0.05 cutoff. [See the uncertainty](https://difflabai.github.io/alz-perturb-gan/simulation.html#checks)

### A separate test of 136 medicines

We also predicted gene changes from chemical structures. Each method picked five medicines. Both lists missed the three statins that met the tau and cell energy criteria in lab neurons. Those tests used concentrations far above our blood estimates. [See our five picks](https://difflabai.github.io/alz-perturb-gan/simulation.html#shortlist) · [Check the statins](https://difflabai.github.io/alz-perturb-gan/simulation.html#misses)

### What’s still open?

Can a medicine help living neurons keep their connections and activity at a concentration that can reach the brain? We would test that in cells from new donors and compare both ways of choosing medicines. [What we would measure](research/treatment/simulation/README.md#next-test)

<!-- end treatment guide -->

<details>
<summary>Earlier drug comparisons and model results</summary>

[Previous comparison in patients](https://difflabai.github.io/alz-perturb-gan/jepa.html)

## Earlier clinical plan

### What we’d check next

Only **149 of 188** people finished the UK study, according to the sponsor. Recovering missing scores could change which medicine looks better. [Follow the missing visits](research/treatment/available_medicines/extension/direct/UK.md)

### Why compare cost?

In a separate US study, nine people assigned galantamine cited cost as a barrier, compared with none assigned donepezil. We’d keep **donepezil** as the low-cost comparison. [Check the prices and assumptions](research/treatment/available_medicines/extension/direct/README.md)

### Did the model help?

The drug comparison came from patients. On 20 other medicines, **ParticleGAN and Google’s CellGemma** barely beat predicting no difference in daily skills. [Check our predictions](research/treatment/current_v17/MOLECULE_FORECAST.md)

## We picked galantamine. The benefit looks small.

**Thinking scores improved relative to placebo in all three trials we matched.** For people with mild to moderate Alzheimer’s dementia, each trial left open whether daily tasks got easier after about six months.

**A broader review found a 2-point advantage on a 100-point daily skills scale.** Nausea was more common with galantamine. Averaging similar trials beat ParticleGAN. [Compare the trials, review and side effects](research/treatment/current_v17/MATCHED_EVIDENCE.md)

![Differences from placebo on a 100-point daily skills scale were minus 0.5, plus 2.5 and plus 0.5. Each 95% interval includes no difference. A broader review estimated a small benefit.](docs/same-question.svg)

## Did we predict slower decline with donanemab?

**Our first forecast got the direction wrong.** Drug targets took us from 26 to 40 of 41 comparisons. In the larger trial both groups lost skills. People on donanemab lost less. Giving real trials more weight fixed our mistake. Brain swelling was a risk. [Check the benefit, risks and forecasts](research/treatment/current_v17/TARGET_FORECAST.md)

![Daily skills at 76 weeks. Predicted −0.62 and −0.87 points, revised to +0.27 and +0.37. Observed +1.71 and +1.22. Smaller trial uncertain.](docs/target-forecast.svg)

## Did one blood pressure drug stand out for memory?

**No clear winner.** Our model picked losartan over lisinopril. We matched people on their other blood pressure medicines and expanded follow-up from 3,296 to 5,744 people. The small difference in new thinking difficulties changed direction. Hydrochlorothiazide users recalled more words than losartan users. Most of the gap was already there when they learned the words. [Compare the survey with a direct trial](research/treatment/current_v17/BLOOD_PRESSURE.md)

![Ten of 15 comparisons had enough follow-up. Matching other medicines increased usable word test comparisons from five to eight. None passed every check.](docs/blood-pressure.svg)

## Fewer dementia reports didn’t mean better thinking.

**Our model picked linagliptin over glimepiride.** Fewer people on linagliptin had serious dementia reports. But when the same study tested thinking over about six years, roughly 28 in 100 in each group declined. We found no reason here to expect better memory. [Check the 30 trials](research/treatment/current_v17/MATCHED_REPORTS.md)

![Of 18 drug pairs, only one had a difference in serious dementia reports we could score. Changing one case left its direction unchanged. Measured thinking showed no clear benefit.](docs/matched-reports.svg)

## Did the cell scores alone pick galantamine?

The cell scores alone put galantamine 13th of 39. It took a separate search combining several kinds of evidence to pick it. Choosing by trial size also kept it. [See all five rankings](research/treatment/current_v17/FORMULATION_CHECK.md)

## What about the other drugs our search picked?

**Two picks showed slower loss of daily skills.** **We found no new use for these drugs.** Of 39 medicines, our four picks included both with encouraging results for daily life. **Resveratrol** came first and **galantamine** fourth. Both results came from secondary trial measures. Fourteen drugs still lack a clear comparison.

**Would we trust the other picks? No.** Semagacestat ranked second. At the higher strength in its trial, people lost everyday skills faster. Our search paired ParticleGAN with Google’s CellGemma. With longer answers, ParticleGAN put galantamine fourth instead of fifth with measured tissue. Removing repeated genes changed all four picks. [Check all four](research/treatment/current_v17/FULL_DECODER.md) · [Earlier ranking](research/treatment/current_v17/SECOND_GENE.md) · [Five other comparisons](research/treatment/current_v17/COMPARATORS.md)

![Daily activity trials for our four picks. Resveratrol and galantamine showed less decline. Semagacestat raised a harm concern. Lanabecestat showed no clear benefit. The measured tissue ranking put galantamine fifth.](docs/daily-skills.svg)

## Did people leave because of adverse events?

**Semagacestat was a bad pick even at the lower dose.** At 100 mg, 121 of 507 left for this reason, versus 51 of 501 on placebo. That’s about **14 more people per 100**. For galantamine and resveratrol, the differences were too uncertain to settle the question. [Check all four picks](research/treatment/current_v17/COMPLETION.md).

![People leaving after an adverse event per 100. We estimated 13.7 more on semagacestat, 1.0 more on galantamine, 0.4 more on lanabecestat and 2.1 fewer on resveratrol. Only semagacestat’s interval excluded zero.](docs/completion.svg)

## Did the new ranking find more drugs that preserved daily skills?

**Galantamine rose from third to first, but the search still found only one of two encouraging results in this test.** One run stopped early. With a proposed fix, ParticleGAN also moved valproate from 23rd to third. We’d set it aside. It showed no overall benefit, and about nine more people per 100 stopped because of adverse events. [Check all four picks and the proposed fix](research/treatment/current_v17/RANK_TRANSFER.md). [The wider search](research/treatment/current_v17/PREFERENCES.md) kept galantamine third. Voting across proposals traded it for resveratrol and kept three warnings.

![The proposed fix put galantamine first, followed by raloxifene, valproate and elenbecestat. Semagacestat stayed out. Resveratrol rose from 27th to 18th, still below the four available places.](docs/rank-transfer.svg)

## Did people improve or stay the same?

**We found 11 more people stable or better, but only one more who improved.** In a small trial of sodium oligomannate, 42 of 83 improved versus 41 of 83 on placebo. Staying stable matters. Neither this trial nor a larger one showed a clear benefit for daily skills. We couldn’t verify current sales. [See how rivastigmine and galantamine did](research/treatment/current_v17/RESPONDERS.md).

![Out of 83 people per group, 42 improved, 35 stayed the same and 6 got worse on sodium oligomannate. On placebo the counts were 41, 25 and 17.](docs/response.svg)

## Can thinking tests predict everyday skills?

**We couldn’t predict the benefit reliably.** In 25 more trials, ParticleGAN got the direction right 13 times. Predicting no difference was just as useful. [Plasma exchange with albumin](research/treatment/current_v17/OUTSIDE.md) stood out in the patient results, but more people left the groups that also received immune globulin. We can’t tell which part helped. **Did the cell model help?** For 20 other drugs we asked CellGemma and ParticleGAN to estimate the gap in daily skills. [The average miss was 1.65 points out of 100](research/treatment/current_v17/MOLECULE_FORECAST.md). Assuming no difference missed by 1.67.

![Daily activity prediction error was 3.99 for ParticleGAN versus 3.89 for no difference. With at least 20 people in each group, it was 1.86 versus 1.85.](docs/outside.svg)

## Did our model spot a benefit from donepezil?

**It caught the direction and missed the size.** We found two overlooked comparisons. At 24 weeks people on donepezil scored about 3½ points better than those on placebo on a 100-point daily skills scale. Our forecasts were under one point. Each study still allowed no difference. In one study, more people left the donepezil group after an adverse event. [Check the trials and our separate galantamine results](research/treatment/current_v17/DAD.md)

![Donepezil at 24 weeks. We predicted 0.68 and 0.60 points above placebo. The studies reported 3.6 and 3.4 points. Both 95% intervals include zero.](docs/dad.svg)

## Did we pick the add-on that slowed loss of daily skills?

**Yes, in one comparison with placebo.** ParticleGAN and CellGemma picked vitamin E over memantine. A simpler method picked it too. People on vitamin E lost 3.15 fewer points on a 78-point daily activity scale than those on placebo. The direct comparison with memantine was inconclusive. Our pick changed when we entered the form in the capsule. This finding does not support starting supplements. [See the limits and safety concerns](research/treatment/current_v17/VITAMIN.md)

![On the daily activity scale, vitamin E preserved 3.15 points versus placebo, memantine 1.98 and the combination 1.76. Only the vitamin E interval excluded zero. All groups declined.](docs/vitamin.svg)

## Did people taking diabetes drugs report fewer thinking problems?

Our model chose **dapagliflozin** over sitagliptin. The trial gave no Alzheimer’s count. We saw no clear difference in new thinking problems among 467 people taking these types of drug. [Check the 11 trials and survey](research/treatment/current_v17/DIABETES_CHOICE.md) · [See the shorter thinking tests](research/treatment/current_v17/METABOLIC.md)

![One of 11 diabetes trials listed Alzheimer’s dementia. It reported zero in both groups. It compared empagliflozin with linagliptin.](docs/diabetes-choice.svg)

## Can the resveratrol result be repeated safely?

In a safety study of **resveratrol**, the daily activity score fell by **6.3 points versus 9.2 on placebo** over a year. This was a secondary finding. People on resveratrol also lost weight.

A smaller trial used a different regimen and was inconclusive. We’d check daily activities, weight and serious harms with the same formulation in an independent trial. The evidence doesn’t justify taking a supplement. [Review the evidence and risks](research/treatment/current_v17/EVERYDAY.md)

**We still can’t confirm any of our first five picks in two neuron cultures.** Resveratrol ranked third of 52. It passed in one culture at about 6,300 times the average spinal fluid level in a human study. The other result is missing. [See every pick and the exposure gap](research/treatment/current_v17/SYNAPSE.md)

**Changing the notation changed the answer.** At the average level measured in spinal fluid, resveratrol ranked 14th of 52. Writing the same chemical structure another valid way dropped it to 42nd. The model can’t choose which form to test. [See what changed](research/treatment/current_v17/RESVERATROL.md)

**Candesartan deserves a closer look for people with high blood pressure and mild cognitive impairment.** Our model and an earlier study both picked it over lisinopril. People on candesartan finished a timed task faster. At a year the groups recalled almost the same number of words, and no clear advantage showed up in daily life. [Check the memory result](research/treatment/current_v17/MEMORY_PRESSURE.md)

**Two of four picks stayed on every list.** We used the shorter model answer and wrote the same 39 molecules three ways. Nicotinamide stayed first despite no clear daily benefit. Resveratrol stayed near the top. Averaging the three answers brought galantamine back into the first four. [Check all three lists](research/treatment/current_v17/NOTATION.md) · [Our rounding check](research/treatment/current_v17/PRECISION.md)

**Our model missed the difference between thinking and daily life.** In 41 trials, using thinking scores to predict daily skills was less accurate than assuming no difference between groups. Nicotinamide ranked first in our shorter cell model test. Its trial showed no clear benefit for daily activities. [Compare three medicines](research/treatment/current_v17/LINKED.md)

**In six more trials, we missed two warning signs.** Our forecasts slightly favored lanabecestat and an immune globulin product. The trial estimates went the other way, with considerable uncertainty. Thinking scores alone gave us little information about everyday skills. [See where the forecasts failed](research/treatment/current_v17/OTHER_TRIALS.md)

[Open the report](https://difflabai.github.io/alz-perturb-gan/) · [Look up 193 medicines](https://difflabai.github.io/alz-perturb-gan/#medicines) · [Compare the three searches](https://difflabai.github.io/copd-perturb-gan/searches/)

</details>

## Did the lab screen find a lead?

**No drug passed both lab checks.** Of **193 medicines**, only 10 had enough data. All 10 fell short. We still need more information for 183.

<details>
<summary>How we checked the lab results</summary>

![Alzheimer’s. Of 193 medicines, 0 passed both checks, 10 fell short and 183 had too little data.](docs/decision.svg)

We also checked 68 pairs of drug levels in a separate analysis. They covered just 11 drugs. None passed the gene test at both levels. [Which tests are missing?](research/treatment/current_v17/PLATES.md) [Rosiglitazone trials](research/treatment/matched_trials/README.md)

<details>
<summary>What did the two lab checks measure?</summary>

1. **Gene activity.** Did the drug move gene activity away from the pattern we saw in brain cells from people with Alzheimer’s? We required a clear change at two drug levels within the estimated range in blood.
2. **Cell growth.** At similar levels, did cells grow at least 80% as much as cells without the drug?

We checked medicines listed in the US or Canada. We needed two reliable lab readings within the estimated blood range. The lower level had to be at most half the higher one. These lab tests can’t tell us whether a drug preserves memory or everyday independence. Drug levels in blood can differ from those in the brain. [How we compared medicines](research/treatment/exposure_gaps/PLAN.md)


[Find missing tests](https://difflabai.github.io/copd-perturb-gan/comparisons/#find?show=all&disease=alz) · [Compare all three diseases](https://difflabai.github.io/copd-perturb-gan/searches/) · [See the 16 Alzheimer’s plans for missing tests](https://difflabai.github.io/copd-perturb-gan/searches/#find?show=fits&disease=alz)

</details>

</details>

## What did ParticleGAN add?

**ParticleGAN 0.19.1 reproduced all 18 current fits.** For donors left out of training, the default model had 11.1% more error than a simple average when predicting the difference between brain cell groups. [What we fixed](research/treatment/current_v17/LABELS.md) · [See the errors and repeat the training](research/treatment/current_v17/RELEASE.md#run-the-current-training-comparison) The tissue profiles from ParticleGAN 0.19.0 matched exactly.

<details>
<summary>Compare the model tests and all earlier rankings</summary>

**The latest release fixed the crash and kept all 20 picks.** With every training family available, 11 passed both tau lab checks. A simpler rule found 12. [Check the ParticleGAN 0.19.1 replay](research/treatment/current_v17/RIDGE.md)

**Both lists found the same possible benefit with resveratrol.** On a separate five-drug test, both picked the same two misses. Two studies of rivastigmine patches found less decline with the higher strength. Our ingredient scores cannot tell strengths apart. [What changed with dose?](research/treatment/current_v17/COMPARATORS.md)

**All 22 positive RNA results came from the same plate.** Five drugs ran on both plates. Using the repeats at 1 µM to estimate how much the plate mattered left only two positive results. Both our combined model and chemistry alone picked four of the original 22 in ten tries. Neither identified a treatment. [What we learned from the repeats](research/treatment/current_v17/CALIBRATION.md)

**Adding reverse search cost us a lab signal.** Suloctidil fell from second to 340th out of 750. The first five missed every tau signal. In the separate test of daily activities, the new list found the same result with galantamine as the simpler searches. [Which drugs dropped out?](research/treatment/current_v17/INVERSE.md)

**We ranked all 1,516 drugs and missed every tau signal in our first five.** Our first signal ranked 195th. Using the first lab reading for both tau and cell energy found four in five. Using tau alone gave us five drugs with low cell energy. [Which comparisons did we recover?](research/treatment/current_v17/EXPANDED.md)

**Nine of 20 passed the tau checks, down from 11.** Eleven remained unclear. ParticleGAN proposed 16 extra compounds, including five that passed. A vote changed two picks and left the total at nine. A random forest got 12 passes and seven unclear results. [See the new choices](research/treatment/current_v17/SIGNED.md)

**Neither familiar tau hit could reach our original top five.** Nifedipine and daunorubicin passed both later checks. No mix of our 16 scores could put either in its group’s top five. Nine other familiar compounds still have unclear results. [What our search could reach](research/treatment/current_v17/ATTAINABLE.md)

**No confirmed pass in the new top five.** Four results were unclear. The three passes further down the list all had low cell energy in at least two human neuron readings. [See the five choices and the safety checks](research/treatment/current_v17/PRIOR_USE.md)

[Did feedback help?](research/treatment/current_v17/ITERATION.md) · [What happened in a second lab?](research/treatment/current_v17/SPIN.md) · [More model tests](research/treatment/current_v17/README.md) · [Earlier results](HISTORY.md)

<details>
<summary>See the earlier lab and ranking charts</summary>

![Eight RNA hits also had human neuron measurements. None reduced Aβ42 to 80% of control. Trazodone reached 93.7% and irbesartan came closest at 82.6%.](docs/search.svg)

![Both ParticleGAN runs found zero repeat signals in ten picks. Models using one or two other cell types each found one. Both found belinostat, which had a growth warning.](docs/methods.svg)

![Lab repeats agreed on the order 54% of the time at the high level and 56% at lower levels. The two ParticleGAN runs agreed 50.0% and 51.5% of the time at the high level.](docs/order.svg)

[Measurements and rankings](research/treatment/repurpose/README.md) · [Scoring protocol](research/PROTOCOL.md)

</details>

</details>

<details>
<summary>Explore the evidence and earlier studies</summary>

[Daily functioning on patch treatment](research/treatment/rivastigmine/README.md) · [Results for rosiglitazone](research/treatment/matched_trials/README.md)

[All comparisons](RESEARCH.md) · [Treatment studies](research/treatment/README.md) · [Study guide](STUDY_GUIDE.md) · [Clinical priorities](STATUS.md#treatment-research)

</details>

## Repository map

[How we tested ParticleGAN with Google’s CellGemma](research/treatment/feedback/within/README.md)

- [`STATUS.md`](STATUS.md) lists current decisions and open questions.
- [`paper_watch/`](paper_watch/README.md) tests ideas from published studies.
- [`configs/`](configs/) and [`scripts/microglia.py`](scripts/microglia.py) configure and run the brain immune cell models.
- `runs/` and `artifacts/` hold local outputs. [Earlier project layout](docs/LEGACY_LAYOUT.md)

[The original perturbation smoke test](docs/archive/early-perturbation-smoke.md) used simulated data.
