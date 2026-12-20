# Study archive

Historical results through 20 December 2026. [Start with the current decision](README.md) · [Compare all rounds](RESEARCH.md)

**No drug passed both lab checks.** We could assess **10 of 193 medicines**. All ten fell short. We still need more data for **183**.

[Compare all three diseases](https://difflabai.github.io/copd-perturb-gan/searches/) · [See the 16 Alzheimer’s plans for missing tests](https://difflabai.github.io/copd-perturb-gan/searches/#find?show=fits&disease=alz)

![Alzheimer’s. Of 193 medicines, 0 passed both checks, 10 fell short and 183 had too little data.](docs/decision.svg)

**We found no new drug for keeping everyday skills.** Both versions of our model picked galantamine. It slowed decline a little on one daily activity scale. A second trial was inconclusive. We missed a weaker clue for resveratrol that needs independent confirmation. [See the four picks and what we missed](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/EVERYDAY.md)

![Both lists found the same small galantamine result in four choices. Three other ParticleGAN picks didn’t pass.](docs/everyday.svg)

**We checked 68 pairs of concentrations in 11 drugs. None passed.** The other drugs lacked two repeated levels we could compare with free blood estimates. [See what’s still missing](research/treatment/current_v17/PLATES.md)

**Rosiglitazone didn’t show a consistent benefit.** Both ParticleGAN runs picked it. We recovered 2,168 scores for everyday skills. A small benefit at the lower amount in one trial didn’t hold up in the other. [Compare the two trials](research/treatment/matched_trials/README.md)

**We could tell drugs apart more often using the lab’s control cells.** CellGemma matched 66% to the right gene changes, up from 45% with our brain model. A real first reading got 88%. This helps design a better test. It doesn’t tell us which drug protects memory. [See the 57 drugs](research/treatment/current_v17/PREDICTIONS.md)

**One compound cleared both early Alzheimer’s cell tests. It missed the follow-up.** We compared 1,056 compounds. Dichlorophene lowered an amyloid marker twice but failed the later tau and cell energy check. [See where the other compounds fell short](research/treatment/current_v17/AMYLOID.md)

**All three rankings picked the same four drugs. One beat placebo on our chosen memory test.** Galantamine also did better in a second trial. The models recovered a known result. We still need a new lead that protects daily life. [See the four results and their limits](research/treatment/current_v17/TRIALS.md)

**What would change the answer?** Check whether a drug reaches brain cells at a level that preserves function across donors, then ask about memory and everyday independence.

[Look up all 193 medicines](https://difflabai.github.io/alz-perturb-gan/#medicines) · [Open the illustrated report](https://difflabai.github.io/alz-perturb-gan/)

[Full report](RESEARCH.md) · [Treatment decisions](research/treatment/README.md) · [Study guide](STUDY_GUIDE.md)

<details>
<summary>Lab results, clinical studies and earlier model comparisons</summary>

**We checked the missing measurements.** We found 23 drugs with a repeated level within our blood estimates. Only 11 had two sufficiently different levels. More measurements at the same level can’t fill this gap. [Check each drug](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/PLATES.md)

![Eleven drugs had two repeated concentrations. None passed the gene check even on average.](docs/repeat-levels.svg)

**ParticleGAN found 3 repeat gene signals in 20 picks. The first reading found 5.** Just 22 of 1,272 compounds were tested within the estimated blood limit. None of those 22 passed both readings. [See which signals disappeared](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/RETEST.md)

![Alzheimer’s repeat RNA hits in 20 choices. First reading 5, ParticleGAN 3 and fresh mixtures 2.](docs/retest-picks.svg)

**All 20 ParticleGAN picks changed the second tau reading. Only nine clearly passed the control.** Separately, nifedipine passed in six submissions. The neuron tests disagreed on cell health, and the lab amount was well above a measured blood peak. [Check all six readings](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/RECHECK.md)

![Among 20 ParticleGAN picks nine passed, two failed and nine were unclear. A model of the first reading found 11 passes.](docs/matched-retests.svg)

**Predicting interference separately gave us 11 clear tau results in 20, up from nine.** The other nine were unclear. The starting rule also got 11. No new medicine emerged. [Compare the tau readings and controls](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/COMPONENT.md)

![In 20 picks the earlier model got nine clear tau results, the combined model 11 and the starting rule 11. Nine new picks stayed unclear.](docs/test-components.svg)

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

**ParticleGAN caught seven low-energy readings, up from four.** A simple cell count found 11 in 20 checks of its own. The best starting rule found eight. [See which changes helped](research/treatment/current_v17/CONTROLLERS.md)

**How well can the search learn a known answer?** We made a score from its 16 inputs using alternating positive and negative weights. The generated rules got 84.9% of the artificial pairs right. The starting rule got 85.1%. [See the model checks](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/CONTROLLERS.md)

![In 20 checks, the first ParticleGAN search caught 4 warnings, the full reading with retention 7, the best starting rule 8 and cell count 11.](docs/controller-check.svg)

**We found six small gene signals in a neural cell line.** We couldn’t verify that any of the six reaches the needed active level in the human brain. We also found that our RNA filter hid 14 of 16 warnings for low cell counts. [See the six and the warnings](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/NEURAL.md)

**In 20 choices, chemical similarity found three of the 17 compounds that passed our amyloid and cell checks. ParticleGAN found none.** Five of its choices lowered the markers, but all five had too few surviving cells.

![105 of 1,056 passed the amyloid marker checks, 17 also retained enough cells, one passed the first tau and energy test, and none cleared both follow-ups.](docs/amyloid-check.svg)

**Cell counts helped spot low energy in neurons.** In 20 checks, counts from a different cell type flagged 11 compounds with low energy. ParticleGAN caught four. We’d keep measuring energy in neurons. [Compare the 20 checks](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/WARNINGS.md)

**The first neuron reading picked three repeat signals in five tries.** Chemistry picked one. The combined model picked none. On later tests, some of the drugs we would have skipped did well. None has shown a memory benefit here. [Compare five choices in human neurons](research/treatment/wider_tests/README.md)

**The model learned the older brain samples better. It still missed all seven neuron signals in its first ten picks.** The first signal ranked 460th of 1,086. Using the first lab reading to choose five retests found three signals. [See where the signals ranked](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/CONTEXT.md)

**We expanded the neural test from six chemical families to 45.** None of the 46 additional compounds repeated the gene change at both amounts. ParticleGAN picked the stronger response 55.5% and 53.3% of the time. A simple average got 56.7% right. [Compare the tests](https://difflabai.github.io/copd-perturb-gan/comparisons/#batches) · [Which compounds counted?](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/measurement_plan/OUTSIDE.md)

**We fixed a scoring problem that pushed 43 medicines to the bottom.** With only ten measured results, every top-ten list includes the same drugs. For drugs with missing data, [46 tests would tell us how far apart the models scored](https://difflabai.github.io/copd-perturb-gan/comparisons/plan.html#alz).

**Restoring 90 drug measurements didn’t add new medicines to the test.** We had plenty of examples of how the same cell lines reacted to other compounds. None in the first stage of training repeated the gene change at both amounts. [What we could learn](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/measurement_plan/MATCHING.md) · [Earlier search](https://difflabai.github.io/copd-perturb-gan/comparisons/#proposals)

**We found a neuron signal that repeated in 53 people in Seattle.** Matching age and sex cut ParticleGAN’s error by 12% in the 48 people aged 80 or older. A simple average from comparable people was more accurate. We still need to test whether a drug that changes this signal can protect memory. [See the second study](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/SEATTLE.md) · [What changed with the release defaults?](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/DEFAULTS.md)

**Could more gene results settle the earlier ParticleGAN comparison?** No. One run picked mycophenolate mofetil, a drug with a growth warning. The simpler model using measured inputs picked ten drugs with no recorded warning. Even if every missing gene result favors ParticleGAN, the extra warning rules out switching. We could settle all 28 differences in gene hits between the ten-drug lists with 46 tests. That count stays at 46 even if we question every single miss. [Eleven shared tests from the two earlier searches](https://difflabai.github.io/copd-perturb-gan/comparisons/#find?show=both&disease=alz) · [Check the possible outcomes](https://difflabai.github.io/copd-perturb-gan/comparisons/plan.html#alz)

Earlier comparison across cells · [See the hidden results](research/treatment/matched_cells/README.md)

Earlier five-pick comparison · [See the repeat tests](research/treatment/drug_readouts/README.md)

**We found no reason to pursue simvastatin for memory loss.** Fewer people reported memory problems in a small study of healthy adults. A trial in 406 people with Alzheimer’s found no slowing of decline on a thinking test. [Compare the two studies](research/treatment/trial_events/README.md)

**Only imatinib matched both planned levels in other cells.** All 11 cell lines fell short. We still don’t know how the nerve cells would respond. [Why the extra data can’t settle it](research/treatment/matched_cells/README.md)

**We found no clear advantage for trazodone.** We compared 962 older adults. New cognitive problems were about as common with trazodone as with the other medicines. [Compare daily life and memory](research/treatment/follow_up_groups/README.md)

**Trazodone helped sleep in one short study.** We found no clear benefit for memory or everyday tasks. Celecoxib, another ParticleGAN pick, did not clearly reduce Alzheimer’s diagnoses. [Check both medicines](research/treatment/missing_reports/README.md)

**Two more trials compared donepezil with other treatments.** One tracked who stayed on treatment. In the other, daily tasks got harder in both groups. Neither fills a gap for the 16 medicines on our missing-test list. [Compare daily skills and treatment use](research/treatment/active_comparisons/README.md)

**No extra pairs in the nerve cell tests.** Only seven medicines had comparable readings near their estimated blood levels. All five of the clearest comparisons reversed order on repeat. [What idelalisib showed](research/treatment/blood_bands/README.md)

**Large differences were no more dependable.** The clearest quarter of drug pairs got the order right 48% of the time in a hidden test. Guessing would average 50%. [What happened on repeat tests?](research/treatment/close_calls/README.md) · [Before filtering](research/treatment/plate_references/README.md)

**Nicotinamide cleared the gene target on just one of five plates.** In an Alzheimer’s trial, researchers could measure it in spinal fluid in only 6 of 19 treated people with samples. A benefit for memory or daily life remains uncertain. [Compare the lab and trial](research/treatment/other_routes/README.md)

**We’d keep nilotinib low on the list.** It didn’t clearly preserve daily skills in the Alzheimer’s trial. In a Parkinson’s trial, more people on the higher dose had a serious event. The difference is uncertain. [See who was affected](research/treatment/shared_placebo/README.md)

**We can put 10 readings on hold.** For five medicines, a repeated miss at one level means that measuring the other level can’t make that pair pass. [Which missing tests could wait?](research/treatment/split_studies/README.md)

**We found two lab levels for 14 more medicines in other cells.** None repeated the change at both levels within our blood estimates. We still need the nerve cell tests. [What did four more studies add?](research/treatment/new_screens/README.md)

**All 28 drugs with uncertain blood levels need new nerve cell readings.** Even the most generous estimates left us without two usable levels for any of them. [What would close the gaps?](research/treatment/free_drug/README.md)

**Two gene changes failed the repeat test.** Adding data from another lab pointed to the same drugs, trazodone and vorinostat. Neither result held up. [Did the extra lab help?](research/treatment/borrow_cells/README.md)

**Images added cell counts for 23 medicines missing data.** None had matching gene tests at two levels. The images came from lung cancer cells. [What did the images add?](research/treatment/image_counts/README.md)

**Did rosiglitazone protect daily skills?** Both ParticleGAN runs picked it. We recovered 2,168 scores at 48 weeks. One study suggested a small benefit at the lower dose. The other didn’t confirm it. [Compare both trials](research/treatment/matched_trials/README.md)

**Nilotinib reached the proposed levels in spinal fluid. Did it help?** In a small trial, both groups lost ground on daily tasks. Eight people were missing from the table. We found no clear advantage over placebo. [Compare the groups](research/treatment/nilotinib/README.md) · [Check the levels](research/treatment/human_observations/README.md)

**Metformin still needs a second lab test.** Fifteen studies reported blood levels high enough for one existing test. Just one of five lab plates showed the gene change. [See the study check](research/treatment/reported_peaks/README.md)

**One apparent signal came at 45 times the estimated blood level.** Only one of two plates showed it. [See the sulindac result](research/treatment/active_forms/README.md)

**Two drugs lowered an amyloid marker. Cell counts fell even more.** In a separate test at the same drug level, albendazole and trifluridine left about half the usual number of nerve cells. Both failed our cell-health check. [See the other lab tests](research/treatment/original_screens/README.md)

**96 of the 183 medicines missing data had a result in a different lab test.** 4 had no clear result in our earlier cell search. Those results can help us decide what to measure next. [Look up the medicines](https://difflabai.github.io/alz-perturb-gan/#screenknown)

**We recovered 9 growth tests from the original experiment.** 4 raised a warning at two neighboring drug levels. We couldn’t confirm any pair of warnings within our blood estimates. [See what changed](research/treatment/cell_functions/README.md)

**A 20-person trial didn’t confirm a memory benefit.** Everyone tried metformin and placebo. The word-list tests showed no clear advantage. People did better on one timed task out of many tests. Daily function showed no clear change. [See the trial results](research/treatment/paired_trials/README.md)

<details>
<summary>Which measurements could we reuse?</summary>

**What did the early test miss?** 1 of 86 medicines showed a warning at two drug levels that the early test missed. [See the change over time](research/treatment/tracked_times/README.md)

**Did the enzyme result repeat?** 1 of 112 medicines slowed the same enzyme in two tests at two levels. It fell short on rechecking. [Check the second reading](research/treatment/cell_readouts/README.md)

**Three of 11 drugs gave repeat signals at levels within our blood estimates.** Idelalisib, lamotrigine and belinostat each stood out. None repeated at both levels in the same cell group. [Did drug-free samples do the same?](research/treatment/solvent_repeats/README.md)

**We found a mismatch in the cell data.** Only nine of ten drugs with two levels had the same cell label at both. None repeated at both levels under a single label. [Which tests should we repeat?](research/treatment/repeat_pattern/README.md) [Earlier comparison](research/treatment/repeat_value/README.md)

**Six of nine two-lab plans fit the blood evidence.** We found lower levels for albendazole. Nilutamide still fits at the original levels. Both drugs need two gene readings and evidence that they reach the brain. [Which tests still fit?](research/treatment/active_parent/README.md)

</details>

**153 of 183 incomplete comparisons need a new drug level.** Only seven have a reading in range. Each needs another amount tested. [Count the missing tests](research/treatment/equal_repeats/README.md)

<details>
<summary>What if the blood estimate changes?</summary>

**For 139 of the 183, the lab tested only one usable level at any amount.** Most were above the blood estimate. For 38 others, every pair missed a required check. [See what’s missing](research/treatment/what_changes/README.md)

</details>

**Did knowing the proteins a drug acts on help?** We found no new lead for preserving memory. Imatinib looked plausible in blood. In a small leukemia study, every spinal fluid reading was below our higher proposed level. [See the protein check](research/treatment/target_check/README.md)

**Could we skip a lower drug level?** We could check just 27 of 169 drugs. The shortcut saved zero tests. [See the repeat check](research/treatment/lower_dose/README.md)

**Can we use a six-hour test to fill a gap?** It missed all eight later gene changes. The two early signals fell short at 24 hours. [Compare the same drug levels](research/treatment/other_times/README.md)

**Vorinostat looked promising at first.** Gene activity moved in the right direction in all 12 control lines of developing nerve cells, but only two cleared our target. In a separate neuron test at the same level, none of eight pairs cleared it. [See the chart](research/treatment/donor_check/README.md)

**Could more data show that ParticleGAN chose better medicines?** Using measured cells instead of generated ones gave exactly the same ten picks in both runs. Across all 172 medicines, one other cell type predicted the gene changes better. [Compare all rankings](research/treatment/what_changes/MODELS.md)

<details>
<summary>Earlier plans for missing readings</summary>

**Our earlier search proposed tests for 25 medicines.** Those proposals used the original blood estimates. We still need to measure the gene changes in brain cells. [Which measurements could help?](research/treatment/missing_levels/README.md)

</details>

**The memory lead weakened on follow-up.** Pantoprazole users recalled more words in one survey. A second survey followed 2,829 people and found no clear difference in new problems with memory, decisions or supervision. [Follow-up results](https://difflabai.github.io/alz-perturb-gan/follow.html) · [Exam comparisons](https://difflabai.github.io/alz-perturb-gan/exams.html) · [Methods and limits](research/treatment/daily_function/README.md)

<details>
<summary>Which results depend on the blood study?</summary>

**For 139 of the 183 gaps, we found just one lab level.** A better blood estimate alone can’t supply the missing gene test. [Which tests can we compare?](research/treatment/source_check/README.md) · [Earlier blood studies](research/treatment/parent_levels/README.md)

</details>

**What’s worth testing next in the lab?**

Trazodone ranked high twice. In a separate study it missed our target for lowering amyloid in brain cells from one person. The next question is whether any drug can keep mature brain cells working at levels that could reach the brain.

[Look up a medicine](https://difflabai.github.io/alz-perturb-gan/#medicines) · [View the report](https://difflabai.github.io/alz-perturb-gan/) · [Data and methods](research/treatment/repurpose/README.md)

<details>
<summary>What were the two checks?</summary>

1. **Gene activity.** Did the drug move gene activity away from the pattern we saw in brain cells from people with Alzheimer’s? We required a clear change at two drug levels within the estimated range in blood.
2. **Cell growth.** At similar levels, did cells grow at least 80% as much as cells without the drug?

In the first search, only 4 medicines had enough data for us to decide. All 4 fell short on gene activity. We checked medicines listed in the US or Canada. We needed two lab readings and an estimate of the highest level of free drug in the blood. If either was missing, we couldn’t judge the drug. Levels in the brain may differ.

[See the separate lab comparison](research/treatment/repurpose/README.md#the-neuron-check)

![Eight RNA hits also had human neuron measurements. None reduced Aβ42 to 80% of control. Trazodone reached 93.7% and irbesartan came closest at 82.6%.](docs/search.svg)

</details>

<details>
<summary>Did ParticleGAN improve the search?</summary>

**Neither ParticleGAN run found a repeat gene change in ten picks.** Models using other cells found one, belinostat. Cell growth was low and the change didn’t hold up at a lower level.

We could compare 169 medicines at one high lab level. Only eight had repeat measurements at two levels within the blood estimates. None passed. Eight is too few to compare lists of ten.

Each of 33 methods picked ten from the same 169 medicines. We compared the first lab plate with the remaining plates together. Just two medicines showed a repeat signal. Neither passed on every plate. In a separate check, we compared the same samples with all three patterns. Both earlier matches held up. Both had growth warnings.

![Both ParticleGAN runs found zero repeat signals in ten picks. Models using one or two other cell types each found one. Both found belinostat, which had a growth warning.](docs/methods.svg)

[Compare all three patterns](research/treatment/specificity/README.md) · [Check all 33 methods](research/treatment/shared_tests/README.md) · [Earlier single-reading chart](research/treatment/shared_tests/original.svg)

**Lab repeats agreed on the drug order 54% of the time.** Guessing averages 50%. We could compare all 169 medicines side by side with another drug. The measurements were too inconsistent to trust a model to fill the gaps. [Did the order repeat?](research/treatment/plate_order/README.md)

![Lab repeats agreed on the order 54% of the time at the high level and 56% at lower levels. The two ParticleGAN runs agreed 50.0% and 51.5% of the time at the high level.](docs/order.svg)

**Can we predict what’s missing?** We hid 140 lower readings for 31 medicines. ParticleGAN and a simpler method each found three positive readings in ten picks. Only seven medicines had any hidden readings within the estimated blood range. [See the comparison](research/treatment/levels/README.md)

**Did a second lab help?** Metformin gave conflicting results. Pazopanib looked promising on average, but dropping one repeat could reverse the result. Even the lowest test was above a revised estimate of free pazopanib in blood. [What the new measurements show](research/treatment/neural/README.md)

**Tretinoin shows why we need nerve cell results.** One lab reported 96% and 100% of its control signal. A separate test counted 76% and 79% as many immature nerve cells at nearby amounts. Nine of 68 planned experiments have two readings in the growth panels. None of those panels tested nerve cells here. [Compare the tests](https://difflabai.github.io/copd-perturb-gan/growth-check/#find?disease=alz&drug=CHEMBL38)

**Can other cells fill the gap?** Only six medicines had enough data to check whether other cells could predict the result in neural progenitor cells. None gave us a positive case to test. [Check the evidence](research/treatment/paired_cells/README.md)

Two drugs still need a match between the forms in lab and blood records. [Check drug identities](research/treatment/available_peaks/README.md)

**We still have trial comparisons for 52 of 183 medicines missing lab data.** We recovered separate scores before people switched between metformin and placebo. The trial remains too small to tell whether metformin helped memory. [Find a medicine](https://difflabai.github.io/alz-perturb-gan/trials.html#find) · [What the trials tell us](research/treatment/hidden_measures/README.md)

**Can a lower reading fill the gap?** For 7 medicines, the higher reading already missed the gene target. Adding only a lower reading cannot make that pair pass. [See which tests matter](research/treatment/exposure_gaps/README.md#which-level-first)

**Could a better estimate change the result?** We need new lab readings for 141 medicines even if we ignore the blood limit. For 18 more, allowing for drug binding in the dish could give us a pair. None would meet the original gene target. [What binding could explain](research/treatment/media_limits/README.md)

**We can plan gene tests for 9 more medicines.** We’d put 4 earlier plans on hold after conflicting growth tests. [Which tests are still worth doing?](research/treatment/growth_panels/README.md) · [Blood levels](research/treatment/exposure_gaps/README.md)

**Did the original results hold up if we required two usable plates?** All ten medicines still fell short. Looking at records for rejected tests did not supply a pair for any of the 183 medicines still missing data. [Check the repeats](research/treatment/exposure_gaps/README.md#repeat-measurements)

**Did the individual plates agree?** At the original levels, eight of the ten medicines still missed on repeated plates. Two had mixed readings. The original study still counts all ten as misses. This time we recalculated the gene change on each plate. [Compare the readings](research/treatment/individual_wells/README.md)

**Can we use the rejected measurements?** No flagged brain cell sample filled a missing comparison. We found just one usable match to check this kind of measurement error. [Check the evidence](research/treatment/flagged_samples/README.md)

**Five medicines met a separate cell target.** All five were tested at levels roughly 179 to 4,000 times the estimated free peak in blood. None of 175 compounds in both human nerve cell studies passed both tests. [What did other cell tests show?](research/treatment/cell_checks/README.md)

**Laduviglusib looked promising on average. Most plates missed.** Six of 13 met the gene target at the higher level and five of 15 at the lower level. [What changed beyond the product lists](research/treatment/wider_plates/README.md)

[How we combined the models](research/treatment/repurpose/README.md#what-particlegan-did) · [All model results](research/treatment/repurpose/performance.csv)

</details>

</details>

<details>
<summary>For contributors</summary>

## Repository map

[How we tested ParticleGAN with Google’s CellGemma](research/treatment/feedback/within/README.md)

- [`STATUS.md`](STATUS.md) lists current decisions and open questions.
- [`paper_watch/`](paper_watch/README.md) tests ideas from published studies.
- [`configs/`](configs/) and [`scripts/microglia.py`](scripts/microglia.py) configure and run the brain immune cell models.
- `runs/` and `artifacts/` hold local outputs. [Earlier project layout](docs/LEGACY_LAYOUT.md)

[The original perturbation smoke test](docs/archive/early-perturbation-smoke.md) used simulated data.

</details>
