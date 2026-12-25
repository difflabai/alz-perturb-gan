# Project status

**Alzheimer’s · Which existing medicines might preserve memory and independence?**

Our machine learning models simulate gene activity in brain cells from people with and without Alzheimer’s.

**Simulation results · 24 December 2026**

Our [two-concentration simulation](research/treatment/simulation/README.md) found no consistent shift among 10 eligible medicines. In the [136-medicine screen](research/treatment/simulation/comparison/assay.csv), both ParticleGAN and a simple average missed all three lab matches.

**What’s next?** Test neuron function at concentrations that can reach the brain. [Explore the results](https://difflabai.github.io/alz-perturb-gan/simulation.html)

**Separate clinical review · 24 December 2026**

**Galantamine or donepezil?** No clear winner for daily skills. In a one-year trial, daily tasks got harder in both groups. The gap was 0.21 points on a 60-point scale. [How we checked the trial](https://difflabai.github.io/alz-perturb-gan/jepa.html#how-we-checked-the-trial)

**Did AI help?** A simple average predicted gene activity best. JEPA raised prediction error by 10.49% compared with our earlier model. [How we tested 70 ParticleGAN models](https://difflabai.github.io/alz-perturb-gan/jepa.html#how-we-tested-the-models)

**What’s next?** Check why people stopped treatment. Compare daily skills and side effects at equal cost to patients.

**22 December 2026** · **We picked galantamine. The benefit looks small.** Thinking scores improved relative to placebo in all three trials we matched. For people with mild to moderate Alzheimer’s dementia, each trial left open whether daily tasks got easier after about six months. A broader review found a 2-point advantage on a 100-point daily skills scale. Nausea was more common with galantamine. Averaging similar trials beat ParticleGAN. [Compare the trials, review and side effects](research/treatment/current_v17/MATCHED_EVIDENCE.md)

Our search picked galantamine. In a separate test on 20 other medicines, **ParticleGAN and Google’s CellGemma** missed the daily skills result by 1.65 points on average. Predicting no difference missed by 1.67. [See where the model missed](research/treatment/current_v17/MOLECULE_FORECAST.md)

[Current treatment questions](https://difflabai.github.io/alz-perturb-gan/#treatment-guide) · [Trial comparisons](RESEARCH.md) · [ParticleGAN release check](research/treatment/current_v17/RELEASE.md)

<details>
<summary>Earlier results and decisions</summary>

**22 December 2026** · **Semagacestat was a bad pick even at the lower dose.** At 100 mg, 121 of 507 left for this reason, versus 51 of 501 on placebo. That’s about **14 more people per 100**. For galantamine and resveratrol, the differences were too uncertain to settle the question. [Check all four picks](research/treatment/current_v17/COMPLETION.md).

**22 December 2026** · **Galantamine rose from third to first, but the search still found only one of two encouraging results in this test.** One run stopped early. With a proposed fix, ParticleGAN also moved valproate from 23rd to third. We’d set it aside. It showed no overall benefit, and about nine more people per 100 stopped because of adverse events. [Check all four picks and the proposed fix](research/treatment/current_v17/RANK_TRANSFER.md). [The wider search](research/treatment/current_v17/PREFERENCES.md) kept galantamine third. Voting across proposals traded it for resveratrol and kept three warnings.

**21 December 2026** · **We found 11 more people stable or better, but only one more who improved.** In a small trial of sodium oligomannate, 42 of 83 improved versus 41 of 83 on placebo. Staying stable matters. Neither this trial nor a larger one showed a clear benefit for daily skills. We couldn’t verify current sales. [See how rivastigmine and galantamine did](research/treatment/current_v17/RESPONDERS.md).

**21 December 2026** · **We couldn’t predict the benefit reliably.** In 25 more trials, ParticleGAN got the direction right 13 times. Predicting no difference was just as useful. [Plasma exchange with albumin](research/treatment/current_v17/OUTSIDE.md) stood out in the patient results, but more people left the groups that also received immune globulin. We can’t tell which part helped.

**21 December 2026** · **It caught the direction and missed the size.** We found two overlooked comparisons. At 24 weeks people on donepezil scored about 3½ points better than those on placebo on a 100-point daily skills scale. Our forecasts were under one point. Each study still allowed no difference. In one study, more people left the donepezil group after an adverse event. [Check the trials and our separate galantamine results](research/treatment/current_v17/DAD.md)

**21 December 2026** · **Yes, in one comparison with placebo.** ParticleGAN and CellGemma picked vitamin E over memantine. A simpler method picked it too. People on vitamin E lost 3.15 fewer points on a 78-point daily activity scale than those on placebo. The direct comparison with memantine was inconclusive. Our pick changed when we entered the form in the capsule. This finding does not support starting supplements. [See the limits and safety concerns](research/treatment/current_v17/VITAMIN.md)

**21 December 2026** · **In six more trials, we missed two warning signs.** Our forecasts slightly favored lanabecestat and an immune globulin product. The trial estimates went the other way, with considerable uncertainty. Thinking scores alone gave us little information about everyday skills. [See where the forecasts failed](research/treatment/current_v17/OTHER_TRIALS.md)

**21 December 2026** · **Our model missed the difference between thinking and daily life.** In 41 trials, using thinking scores to predict daily skills was less accurate than assuming no difference between groups. Nicotinamide ranked first in our shorter cell model test. Its trial showed no clear benefit for daily activities. [Compare three medicines](research/treatment/current_v17/LINKED.md)

**21 December 2026** · **Two of four picks stayed on every list.** We used the shorter model answer and wrote the same 39 molecules three ways. Nicotinamide stayed first despite no clear daily benefit. Resveratrol stayed near the top. Averaging the three answers brought galantamine back into the first four. [Check all three lists](research/treatment/current_v17/NOTATION.md)

**21 December 2026** · **Neither showed a clear benefit.** Dapagliflozin ranked third of nine and empagliflozin ranked last. We checked both against thinking tests in people, including results missing from the trial registry. The studies lasted four and twelve weeks. They can’t tell us who stays independent longer. [See what the tests measured](research/treatment/current_v17/METABOLIC.md)

**21 December 2026** · **Candesartan deserves a closer look for people with high blood pressure and mild cognitive impairment.** Our model and an earlier study both picked it over lisinopril. People on candesartan finished a timed task faster. At a year the groups recalled almost the same number of words, and no clear advantage showed up in daily life. [Check the memory result](research/treatment/current_v17/MEMORY_PRESSURE.md)

**21 December 2026** · **Changing the notation changed the answer.** At the average level measured in spinal fluid, resveratrol ranked 14th of 52. Writing the same chemical structure another valid way dropped it to 42nd. The model can’t choose which form to test. [See what changed](research/treatment/current_v17/RESVERATROL.md)

**21 December 2026** · **Two picks showed slower loss of daily skills.** The 39-drug ranking found resveratrol and galantamine. Removing repeated genes changed all four picks. The second pick, semagacestat, worsened function at the higher dose in its trial. [What we learned](research/treatment/current_v17/FULL_DECODER.md)

**21 December 2026** · **Our third choice, resveratrol, passed one test at about 6,300 times the average spinal fluid concentration in a human trial.** The second culture result is missing. None of our five choices has a confirmed pair. [Compare the picks and the doses](research/treatment/current_v17/SYNAPSE.md)

**21 December 2026** · **Neither pick improved daily function clearly.** Out of five drugs the model and measured data picked the same two. Nearly all participants in one trial lacked full follow-up. Two trials favored higher-strength rivastigmine patches on daily activities. The model can’t distinguish doses. [Additional trials](research/treatment/current_v17/COMPARATORS.md)

**No drug passed both lab checks.** We could assess **10 of 193 medicines**. All ten fell short. **183** still lack data. A separate [neural experiment](research/treatment/neural/README.md) found no reliable lead. [What could we check next?](research/treatment/first_result/README.md)

**20 December 2026** · **We checked 68 pairs of concentrations in 11 drugs. None passed.** The other drugs lacked two repeated levels we could compare with free blood estimates. [See what’s still missing](research/treatment/current_v17/PLATES.md)

**21 December 2026** · **Nine of 20 passed the tau checks, down from 11.** Eleven remained unclear. ParticleGAN proposed 16 extra compounds, including five that passed. A vote changed two picks and left the total at nine. A random forest got 12 passes and seven unclear results. [See the new choices](research/treatment/current_v17/SIGNED.md)

**20 December 2026** · **Extra training rounds left nine tau results unclear.** ParticleGAN kept 19 of its first 20 compounds. Eleven passed after one or four rounds. A random forest got 12 passes and seven unclear results. No new medicine emerged. [See why nine stayed unclear](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/ITERATION.md) [What limited the search?](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/CHOICE.md)

**20 December 2026** · **The Alzheimer’s panel helped tell drugs apart in blood.** In a test on 128 drugs, ParticleGAN’s search matched the right drug over a rival 56.2% of the time. A simpler rule got 57.6%. One result depended on the choice of control. It didn’t repeat in the second group of people. [Compare the labs](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/SPIN.md)

**20 December 2026** · **We found no new drug for keeping everyday skills.** Both versions of our model picked galantamine. It slowed decline a little on one daily activity scale. A second trial was inconclusive. We missed a weaker clue for resveratrol that needs independent confirmation. [See the four picks and what we missed](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/EVERYDAY.md)

**20 December 2026** · **No drug passed twice.** Of 17 drugs with a second trial, 15 missed at least one test and two are still unclear. [Compare the 17 pairs](research/treatment/current_v17/RECOVERY.md)

**21 December 2026** · **Resveratrol rose from 28th to 3rd of 39.** Reading a second gene brought it into the top four with or without ParticleGAN. It fell to 13th when we subtracted the response in reference tissue. [Compare both directions](research/treatment/current_v17/SECOND_GENE.md)

**20 December 2026** · **Two of 121 compounds repeated a blood RNA change. Neither passed the full test.** One, SGC-CBP30, came close enough to help check how we measure the response. It’s a research tool. [Compare the 121 drugs](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/BLOOD_DRUGS.md)

**20 December 2026** · **The blood model picked up differences between people with and without Alzheimer’s. It couldn’t reliably predict who progressed.** We tested that question in 52 people with mild impairment. Adding either model to age and sex made the ordering slightly worse. [Compare diagnosis with later progression](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/BLOOD.md)

**20 December 2026** · **Predicting interference separately gave us 11 clear tau results in 20, up from nine.** The other nine were unclear. The starting rule also got 11. No new medicine emerged. [Compare the tau readings and controls](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/COMPONENT.md)

**20 December 2026** · **All nine flagged compounds looked good on amyloid. Seven had fewer than half as many surviving cells as the control.** This held across six new chemical families in one donor’s cells. A different lab found a weaker signal in the four compounds it checked. We’d require direct cell counts before trusting these marker changes. [Check the 121 added compounds and the other lab](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/SURVIVAL.md)

**20 December 2026** · **We found a reason to double-check falling tau.** Eight compounds had low activity in both bone cells and neurons and a separate survival test. All eight fell below half the control value. They came from just three chemical families. [Compare the cell checks](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/THREE.md)

**20 December 2026** · **All 20 ParticleGAN picks changed the second tau reading. Only nine clearly passed the control.** Separately, nifedipine passed in six submissions. The neuron tests disagreed on cell health, and the lab amount was well above a measured blood peak. [Check all six readings](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/RECHECK.md)

**20 December 2026** · **ParticleGAN found 10 second-test hits in 20 picks. A simple model picked 11.** Six compounds passed all four available readings. None had a verified match to the tested exposure in the brain. [See which six passed all four checks](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/FIRST.md)

**20 December 2026** · **ParticleGAN found 3 repeat gene signals in 20 picks. The first reading found 5.** Just 22 of 1,272 compounds were tested within the estimated blood limit. None of those 22 passed both readings. [See which signals disappeared](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/RETEST.md)

**20 December 2026** · **The paired model missed all 13 drugs that lowered the tau ratio while keeping cell energy above our cutoff.** It got 80% of pairs right. The closest match ranked 11th in its group, and we had only five places per group. [Compare 20 picks](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/PAIRED.md)

**20 December 2026** · **We could tell drugs apart more often using the lab’s control cells.** CellGemma matched 66% to the right gene changes, up from 45% with our brain model. A real first reading got 88%. This helps design a better test. It doesn’t tell us which drug protects memory. [See the 57 drugs](research/treatment/current_v17/PREDICTIONS.md)

**20 December 2026** · **All three rankings picked the same four drugs. One beat placebo on our chosen memory test.** Galantamine also did better in a second trial. The models recovered a known result. We still need a new lead that protects daily life. [See the four results and their limits](research/treatment/current_v17/TRIALS.md)

**20 December 2026** · **ParticleGAN caught seven low-energy readings, up from four.** A simple cell count found 11 in 20 checks of its own. The best starting rule found eight. [See which changes helped](research/treatment/current_v17/CONTROLLERS.md)

**20 December 2026** · **One compound cleared both early Alzheimer’s cell tests. It missed the follow-up.** We compared 1,056 compounds. Dichlorophene lowered an amyloid marker twice but failed the later tau and cell energy check. [See where the other compounds fell short](research/treatment/current_v17/AMYLOID.md)

**20 December 2026** · **Cell counts helped spot low energy in neurons.** In 20 checks, counts from a different cell type flagged 11 compounds with low energy. ParticleGAN caught four. We’d keep measuring energy in neurons. [Compare the 20 checks](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/WARNINGS.md)

**20 December 2026** · **We found six small gene signals in a neural cell line.** We couldn’t verify that any of the six reaches the needed active level in the human brain. We also found that our RNA filter hid 14 of 16 warnings for low cell counts. [See the six and the warnings](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/NEURAL.md)

**20 December 2026** · **The model learned the older brain samples better. It still missed all seven neuron signals in its first ten picks.** The first signal ranked 460th of 1,086. Using the first lab reading to choose five retests found three signals. [See where the signals ranked](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/CONTEXT.md)

**19 December 2026** · **We expanded the neural test from six chemical families to 45.** None of the 46 additional compounds repeated the gene change at both amounts. ParticleGAN picked the stronger response 55.5% and 53.3% of the time. A simple average got 56.7% right. [Compare the tests](https://difflabai.github.io/copd-perturb-gan/comparisons/#batches) · [Which compounds counted?](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/measurement_plan/OUTSIDE.md)

**19 December 2026** · [Shared neurons in two cohorts](research/treatment/current_v17/SEATTLE.md) **A second study supported the direction of the measured difference.** We kept 53 people in Seattle out of training. Using 28,112 common genes let us fit complete panels after the first projection failed the coverage check. Among 48 older people, matching the age group and balancing sex reduced ParticleGAN’s group error from 1.48 to 1.30. The same adjustment gave a measured average with error 1.25. Keep the measured benchmark. No medicine moves up on this result.

**19 December 2026** · [ParticleGAN 0.19.0](research/treatment/current_v17/UPGRADE.md) **The model learned the difference in the training samples.** For new donors, a simple average estimated the change in neuron gene activity more accurately. The 48 earlier model fits gave the same numerical results on the new release. This check leaves the drug list unchanged.

**17 December 2026** · **Fifteen first readings could test whether ParticleGAN finds more repeat gene signals.** The methods disagreed on 15 medicines. All lack readings at both chosen levels in neural precursor cells. [See the 15 tests](https://difflabai.github.io/copd-perturb-gan/comparisons/#find?show=first&disease=alz)

**17 December 2026** · [Matching levels first](research/treatment/paired_levels/README.md) **We could compare seven medicines at levels within our blood estimates, up from four.** None passed the gene test. Seven medicines were too few to compare lists of ten. The three additions were decitabine, idelalisib and vorinostat. None supplies a result on memory or independence.

**17 December 2026** · [Human neuron screen](research/treatment/wider_tests/README.md) **The first neuron reading picked three repeat signals in five tries.** Chemistry picked one. The combined model picked none. On later tests, some of the drugs we would have skipped did well. None has shown a memory benefit here. This repeated marker test cannot establish a memory or independence benefit.

**17 December 2026** · [Did either model combination pick repeat cell results?](research/treatment/drug_readouts/README.md) Both picked losmapimod among 105 compounds. The first measured run also found medroxyprogesterone acetate. No observed gain from ParticleGAN over measured profiles. Retrospective, no evidence here of functional recovery.

**17 December 2026** · [Do measured neuron responses change the shortlist?](research/treatment/tissue_check/README.md) We checked two public drug studies in human neurons. Even the lowest tested levels were roughly 12,150 times the earlier free blood estimate for bumetanide and 160 times for sildenafil. A single gene could reverse the sildenafil result at the two highest levels. No evidence of preserved function at credible brain exposure.

**17 December 2026** · [Can we borrow the missing gene measurements?](research/treatment/matched_cells/README.md) Of 183 gaps, 61 had matching tests in other cell lines within the blood estimate. No drug passed the gene threshold in the 17 known comparisons. Only imatinib had both planned levels in other cells. No neural result was filled in.

**17 December 2026** · [How did people fare on trazodone?](research/treatment/follow_up_groups/README.md) Among 962 adults aged 60 or older, we found no clear difference in new cognitive limitations. We saw more cognitive problems with celecoxib than ibuprofen after adjustment. The result varied with the choice of comparison medicine. The survey did not require Alzheimer’s disease.

**17 December 2026** · [What did the missing reports add?](research/treatment/missing_reports/README.md) We matched six comparisons to trial records without results tables. Two ParticleGAN picks gained their first entry in the main trial table. Trazodone improved sleep in a small study. We found no clear evidence here that it preserves independence or that celecoxib prevents dementia.

**17 December 2026** · [Can we use trials between two treatments?](research/treatment/active_comparisons/README.md) Two randomized studies compared donepezil with alternatives. One tracked treatment use, the other compared daily skills in mild cognitive impairment. Neither had an untreated group. None of our 16 drug test plans gained a comparison in the intended population.

**17 December 2026** · [Can blood levels give us more comparisons?](research/treatment/blood_bands/README.md) All 20 pairs from seven medicines could be checked already. The five largest differences reversed on repeat. Idelalisib repeated both gene patterns at one lower level in one cell group. The adjacent levels missed. No improvement in memory or everyday function was measured.

**17 December 2026** · [Did larger differences hold up?](research/treatment/close_calls/README.md) The clearest 856 pairs matched the hidden order 48% of the time with equal weight per medicine. Eight drugs remained in the comparison within the earlier blood estimates with adequate nearby growth. We cannot reliably fill these gaps from other readings.

**17 December 2026** · [Can we compare drugs tested separately?](research/treatment/plate_references/README.md) Separate readings matched the hidden order about half the time at 10 µM across 167 medicines. Neither ParticleGAN run gave a reliable improvement. Only eight medicines fit both blood estimates and growth checks in the comparison. Keep the direct tests and the functional requirements for memory and independence.

**17 December 2026** · [Could another form fill the exposure gaps?](research/treatment/other_routes/README.md) None of 28 comparable catalogue entries reached our lowest nerve cell reading. In a separate Alzheimer’s trial [sample analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC11895359/), six of 19 people had measurable nicotinamide in spinal fluid after a year on the drug. One of five lab plates met the gene target at the only tested level. Neither result shows that nicotinamide preserves memory or independence.

**17 December 2026** · [How many people had a serious event?](research/treatment/shared_placebo/README.md) A Parkinson’s trial reported 22 serious events in 17 people, including nine of 25 on the higher nilotinib dose and three of 25 on placebo. The direct dose comparison is uncertain. We still see no clear benefit for daily living in Alzheimer’s. Shared placebo comparisons take our overall serious event coverage to 105 of 183 medicines.

**17 December 2026** · [What can we learn from safety reports?](research/treatment/trial_events/README.md) We matched overall serious event counts to placebo for 104 of 183 medicines with missing lab data. We found memory, thinking or dementia reports for 22. The simvastatin study enrolled healthy adults. A separate trial of 406 people with Alzheimer’s found no slowing of cognitive decline. We found no new treatment lead.

**17 December 2026** · [Which missing tests could wait?](research/treatment/split_studies/README.md) We can defer ten readings for five fixed pairs while keeping all 16 follow-ups at other levels. For four of 14 medicines with enough data in range, different plates could reverse two initial misses. A fixed pair is the limit of the conclusion.

**17 December 2026** · [What did four more studies add?](research/treatment/new_screens/README.md) In other cells, 14 previously incomplete medicines had two levels we could check within the blood estimate. None passed at both. Topotecan repeated in liver cells only at high levels where growth fell in separate tests. We still need nerve cell measurements.

**17 December 2026** · [How often did drug-free samples repeat?](research/treatment/solvent_repeats/README.md) Among 11 medicines with matched plates inside our blood estimates, three repeated at a level in one cell group. No drug repeated at both levels in a single group. At 10 µM a few plate sets produced more drug-free repeat signals than treated signals. That difference was uncertain.

**17 December 2026** · [Which nerve cell results repeated?](research/treatment/repeat_pattern/README.md) Of ten drugs with both levels in range, nine had matching cell labels. No drug repeated at both in a single label. The full pattern increased prediction error by 10.6% at 10 µM. Ranking by the first reading caught more repeats in ten picks than either ParticleGAN run across 5,000 changes of plate order.

**17 December 2026** · [Which tests still need new data?](research/treatment/free_drug/README.md) All 28 medicines with uncertain blood levels need more nerve cell measurements. We tried another source for the free fraction of 93 drugs. In a separate check of growth data, the higher lidocaine plan no longer fits the smallest patch estimate. The lower pair still has support from both labs. There is no evidence of memory benefit here.

**17 December 2026** · [Could another lab help choose nerve cell tests?](research/treatment/borrow_cells/README.md) We got the same two initial matches with and without leukemia cell data. Neither cleared the repeat check. Both models missed the four matches in 67 other drugs.

**17 December 2026** · [Rosiglitazone and everyday independence](research/treatment/matched_trials/README.md). Two 48-week trials yielded 2,168 daily-function scores. No clear benefit emerged. Swelling was more frequent on the higher dose.

**17 December 2026** · [Nilotinib and daily function](research/treatment/nilotinib/README.md). We recovered scores for 29 of 37 people and compared spinal fluid changes for 20. Neither comparison gives us a clear reason to move nilotinib ahead.

**Earlier work · 12 December 2026**

[Replicate the EC5026 mouse learning curve](research/treatment/ephx2/share.md) and check [losmapimod exposure](research/treatment/glia/p38/share.md). In [198 people on rivastigmine](research/treatment/rivastigmine/README.md), 81 held one score while the other worsened. Baseline models missed the target for predicting preservation of both cognition and daily function. No new intervention has demonstrated benefit in people here. [Decisions and evidence](research/treatment/README.md) · [Earlier PRs](research/treatment/previous.csv)

[Current treatment report and leaderboards](RESEARCH.md)

Earlier project index from 2026-12-03. A dated
handoff or `CAL_GPU0_V1_*` observation describes the run when it was
written. Some older `TAKEOVER.txt` files still describe work as live.
Use the study's completion or result receipt for its outcome. If a
summary here disagrees with that receipt, the receipt takes precedence.
The [current default](#current-default) identifies the selected CLI
configuration and the evidence for that choice.

</details>

## Treatment research

**Program aim.** Preserve memory and everyday independence with acceptable harms. Memantine anchors the program to an existing treatment with modest randomized evidence on daily function. Our experimental leads still need evidence of benefit in people. [Standing agent goal](AGENTS.md)

| Treatment decision | What we have | What would change the decision |
| --- | --- | --- |
| Should we let ParticleGAN choose the next five medicines? | Our [first five](research/treatment/simulation/README.md) missed all three medicines with lower tau and preserved cell energy. Both the model and the average scored 0 of 5. | Require a better yield than the average for viable, functioning neurons at credible brain exposures in independent donors. |
| Does galantamine preserve daily skills better than donepezil? | The [one-year trial](research/treatment/available_medicines/extension/direct/UK.md) showed 0.21 points less decline on galantamine out of 60. The interval allows either to be better. | Keep donepezil as the low-cost reference. Seek missing scores and compare skills, continued treatment and harms at equal cost. Require a meaningful, independently supported benefit before changing the choice. |
| Should JEPA guide a CLEC5A simulation? | [Seventy ParticleGAN fits](research/treatment/seaad_jepa/BENCHMARK.md) showed higher error with JEPA than PCA in both designs. A simple average gave the smallest error. | Stop the simulation. Reconsider model-based selection only after predicting a measured functional response at a tolerable exposure for unseen drugs better than a simple evidence ranking. |
| Can we find cell-assay hits beyond the first five drugs? | On a full independent 1,258-drug Alzheimer’s neuron screen, a survival-aware chemical-neighbor model found 7 hits in 50 family-held-out picks, against 0.77 expected at random. Four of the seven met the lower-concentration amyloid retest. Excluding one mixture and rebuilding the folds gave 4/50, below the required five. Systematically excluding registry-identified heterogeneous substances gave 6/50. Atorvastatin’s earlier favorable tau signal coexisted with marked impairment of developing neuron branches in an independent assay. [Discovery writeup and list](paper_watch/drug_screen/DISCOVERY.md) | Test the novel picks blind across independent donors with neuronal branches, synapses and electrical function alongside counts. Use atorvastatin as an injury control and fluvastatin as a biomarker comparator. |
| Which marketed drugs does our model pick from structure alone? | Among 401 oral drugs absent from training, none was predicted to clear both the tau and ATP cutoffs. Eliglustat, letermovir, atrasentan, pitavastatin and maralixibat led the 319 drugs with no direct chemical-family link. Four measured marketed hits were statins. Atorvastatin and fluvastatin passed again. [Inference ranking and measured results](paper_watch/drug_screen/market/README.md) | Use pitavastatin to test the class pattern against the network’s prediction. Compare fluvastatin and pravastatin as measured positive and negative controls. Require preserved neuronal structure and function at achievable brain exposure. |
| Can a change reduce harm while preserving the intended effect? | Fewer patients had nausea or vomiting with rivastigmine patches, and fewer had MRI-detected swelling with modified donanemab titration. At a matched tau change, astrocyte ATP was about 92% of control with efavirenz, 44% with atorvastatin and 14% with simvastatin. [Patient and cell comparisons](paper_watch/treatment_harms/README.md) | For efavirenz, compare the parent and its breakdown product at measured human exposures and require preserved connections and electrical function in independent donors. Keep targeted side effects, new harms and retained benefit as separate outcomes. |
| Which network pick is worth following? | Efavirenz ranked sixth of 303 in its held-out fold. In a five-person pilot, a product of brain cholesterol turnover rose 12% and 14% in CSF in the two higher-dose participants. A breakdown product injured neuronal connections in another study. [Lead assessment and frozen prediction](paper_watch/functional_rescue/EFAVIRENZ.md) | Score the day-84 CSF prediction for the independent 50 mg arm versus placebo when reported. Test neuronal structure, electrical activity and survival at human exposures to both drug and metabolite before advancing it. |
| Which endpoint detects a known treatment effect? | The measured tau cutoff and neural shortlist missed all four established symptomatic drugs tested. With memantine, published amyloid-challenged cultures retained 60 µm of axon length versus 35 µm with injury alone and 81 µm in controls. Oxidative stress fell in 19 of 19 donor lines. A trained one-hour forecast missed the individual-donor criterion. Saracatinib looked similar on spontaneous firing and failed to show patient benefit. [Functional benchmark and clinical comparison](paper_watch/functional_rescue/README.md) | Include memantine and saracatinib as clinical reference points. Compare surviving neurites and electrical activity across donors at supported brain exposures. |
| Which measured drug effects deserve a repeat? | A trained rule given one measurement recovered 18 positives in 50 retests, against 12 for a simple margin. Swapping replicates gave 15 versus 16. Both found five in ten in the selected confirmation table. [Drug-ranking study](paper_watch/drug_screen/README.md) | Compare equal-size frozen retest lists on a fresh donor or independently run plate. Keep the simple rule as a comparator. |
| Does a shortlist protect neurons? | An independent human-neuron screen flagged berberine as cytotoxic at 0.5 and 5 µM despite its favorable tau and ATP measurements. Another lab showed that APOE3 astrocytes reduced damage to neuronal branches under lipid stress. [Cross-assay evidence](paper_watch/drug_screen/README.md#what-changes-a-discovery-decision) · [Human coculture study](https://pubmed.ncbi.nlm.nih.gov/41867897/) | Use that injury model to benchmark rescue. Freeze a shortlist and an evidence-based comparator before blinded measurements of neuronal branches, electrical activity and viable cells across donors. |
| Which genetic findings justify a functional test? | SLC9A8 shifted astrocyte RNA toward control in both batches. APOE deletion lowered oxidation-sensitive fluorescence and raised a protein-folding stress marker. CLEC5A has a disease-stage association and supporting mouse work. [Astrocyte measurements](cellgemma-alz/astrocyte-holdout/outcomes/README.md) · [CLEC5A evidence](docs/prima-mente-suggestion.md) | Test whether astrocyte changes preserve neighboring neurons. For CLEC5A, measure amyloid handling, inflammation and synapse loss together. Retinal damage after reducing SLC9A8 in mice weighs against broad inhibition. [Retinal evidence](https://pubmed.ncbi.nlm.nih.gov/29958869/) |
| Can the models choose an unseen intervention? | PR 45 scored measured knockouts. The neuronal repeatability test stopped. The astrocyte test stopped at 0.277 against a required 0.30, with 61 reserved targets still sealed. The NeuroKO model comparison scored distributions of known targets. [PR 45 audit](cellgemma-alz/README.md) · [Neuronal gate](paper_watch/notes/neuroko_stage_a.md) · [Astrocyte gate](cellgemma-alz/astrocyte-holdout/README.md) · [Model card](paper_watch/notes/neuroko_v12_40k_model_card.md) | Reopen prediction when a measured outcome repeats well enough to rank interventions. Freeze the ranking without access to held-out responses. |
| Which human observations can guide selection? | The SEA-AD cognition-at-matched-pathology analysis had 23 distinct donors and all three uncertainty intervals included chance. The microglia models and the HypoAD and PsychAD comparisons characterize disease states. [Cognition readout](paper_watch/notes/seaad_resilience_contrast.md) · [Cohort studies and access gaps](paper_watch/README.md) | Validate a human subgroup or readout in independent donors and show how it changes who or what to test. Model fit and calibration remain useful where they change that choice. |
| Is a cellular effect reachable and tolerable in people? | The drug screen used one nominal concentration. It supplies neither human brain exposure nor long-term safety or patient outcomes. [Screen conditions](paper_watch/notes/familial_ad_drug_screen.md) | Compare active concentration with free drug exposure at the site of action at tolerated doses. Record relevant harms and exposure uncertainty. A clinical study must measure cognition or daily function over time. |

**Separate efavirenz follow-up.** Carry efavirenz forward for a mechanism and safety check. The human-cell comparison supports testing whether its apparent advantage for astrocytes survives realistic exposure to the parent drug and its metabolite. The latter can also activate the target enzyme and injure neuronal connections. The original ranking still recovered only one repeat tau-plus-viability hit in 50 picks. Keep the simple ranking alongside any neural shortlist. The program milestone remains a blinded demonstration of neuronal protection at achievable exposure. [Efavirenz decision](paper_watch/functional_rescue/EFAVIRENZ.md) · [Original model comparison](paper_watch/drug_screen/README.md)

**Stretch goal.** To test reversal, document a loss of function before starting treatment, follow the same outcome over time and compare recovery with untreated controls. Preventing additional damage is already a worthwhile result. Recovery in a dish would justify further study. Evidence for regained memory or independence would have to come from people.

## Current default

The CLI default ([config](configs/microglia_default.json),
[CLI](scripts/microglia.py)) is `microglia-empf-countshape-v1`: ParticleGAN
0.10.0, native EMPF preset, `pbulk`, `hvg2000`, 20,000 updates, `lazy_k=1`,
generator/critic/prior learning rates 0.012/0.018/0.03. The readout is
`cellshape@0.5:biascal:stagehalf`.

- Status `owner-selected-experimental`. The default did not pass the
  prospective promotion rule and is not population-qualified
  ([selection record](analysis/default_empf_20261117/selection.json)).
- `generate` loads **one** retained fit: fold 0, seed 0 (25 training donors, 12
  held-out development donors). It is not a full-cohort refit.
- The published report and its biological findings (CLEC5A and others) still
  describe the frozen ParticleGAN 0.9.7 models. A separate [EMPF gene-query study](analysis/query_tool_20261120/CONFIRMATION_FOLLOWUP.md) checked CLEC5A across 18 fits.

## Fold 0/seed 0 pilot

The items below come from the single pilot fold and seed (fold 0, seed 0) and
its 12 held-out development donors; see the fold/seed confirmation section for
the 17-fit results.

- **EMPF against the previous 0.9.7 default**
  ([comparison](analysis/empf_comparison_20261117/completion/comparison.json)):
  profile RMSE, SD interval score and combined interval score improve by 1.57%,
  2.36% and 0.67%. Gene mean, detection and log-variance errors and coverage
  get worse.
- **Empirical resampling still wins** both interval scores (SD .6186 against
  .8063 for EMPF; combined .8448 against .9452). The broad goal of beating
  empirical resampling is not met.
- **Coverage pilot** ([README](analysis/coverage_empf_20261117/README.md)): a
  quarter-contraction readout raises SD coverage 58.3% to 62.2% and combined
  coverage 69.2% to 71.5% on the same weights. SD-only calibration on disjoint
  six-donor halves widens the SD bounds: SD and combined coverage reach 86.7%
  and 83.7% on top of the quarter readout, and 85.6% and 82.8% on the default
  readout. With six calibration donors and a nominal 80% level, the conformal
  rank is 6 (the largest score), so the nominal split-conformal level is 6/7
  (85.7%), not 80%. That level is marginal and per coordinate, and assumes
  exchangeable donors; these donors were also reused during development. The
  default readout is unchanged.
- **Conditional-residual probe**
  ([README](analysis/particlegan_review_20261117/README.md)): in a controlled
  two-group CPU example, EMPF's transport residual reports a perfect match after
  two conditions swap their spreads when inputs are wider than 64 features
  (tested at 65 and 2,150). The default trains with 2,150. A [matched training study](https://github.com/difflabai/alz-perturb-gan/pull/28)
  evaluates a condition-aware alternative. `tests/test_empf_conditional_probe.py` pins the probe values
  against the frozen 0.10.0 release, with two strict expected failures for the
  wide widths.

## Fold/seed confirmation (completed 2026-11-20)

[analysis/coverage_empf_confirm_20261120](analysis/coverage_empf_confirm_20261120/README.md),
declared in commit `d578e83` before any of its fits existed: 17 new native EMPF
fits (folds 0-8, seeds 0-1, without the pilot), all trained and scored, no
failures. The scorer reproduces the pilot exactly.

- **Quarter-contraction readout: PASS.** All ten pre-declared gates pass on the
  mean and both interval scores improve in every repeat. SD interval score
  .720 to .640 (15/17 fits), combined .937 to .898 (16/17), SD coverage 60.2%
  to 63.5%, combined 70.5% to 72.5%, profile RMSE unchanged. Costs inside the
  limits: slightly more PC-space over-dispersion and cell energy +.009.
- **SD calibration: CONFIRMED** on both readouts. On the default readout SD
  score .720 to .605 and combined .937 to .879 (17/17 each), coverage 87.5% SD
  and 84.1% combined (nominal level about 86-88% with six or seven
  calibration donors).
- **EMPF against the previous 0.9.7 default does not hold up across folds**
  (descriptive): profile RMSE .4895 against .4853 (EMPF better in 6/17), SD
  score .720 against .710 (6/17), combined .937 against .923 (7/17), all within
  the previous default's own stream-to-stream spread. The pilot's advantage
  was specific to fold 0/seed 0.
- The raw quarter readout had a higher combined interval score than raw
  stage-blind empirical resampling (.898 against .876). Comparing calibrated
  default EMPF with raw resampling gave SD scores of .605 and .665 and
  combined scores of .879 and .876.
- In a [post-hoc matched comparison](analysis/coverage_empf_confirm_20261120/README.md#matched-empirical-calibration-follow-up), applying the same SD calibration to both methods
  gave lower SD scores for default EMPF in all 17 fits (.605 against .669)
  at similar coverage (87.5% against 87.2%). Combined scores were .879 and
  .877. All 37 donors had participated in development.

No default was changed. Whether to adopt the quarter readout and/or the SD
calibration, and whether to keep EMPF as the default, are owner decisions.

## Choosing a readout on the development data

For generated counts, `python scripts/microglia.py generate --profile quarter-contraction` selects the quarter-contraction readout on the retained fit. Across the 17 nonpilot fits it improved the raw SD interval score from 0.720 to 0.640. The default profile still uses half contraction. [Runtime and reproduction](analysis/default_empf_20261117/README.md)

For donor-summary intervals, using quarter contraction on the first 30 SD coordinates and half contraction on the rest improved the raw SD score to 0.578 and the combined score to 0.865. The same rule lowered both scores on every confirmation fit relative to either uniform readout. A separate model that calibrated the lower and upper tails on held-out development donors gave the half-contraction readout a combined score of 0.825, versus 0.837 for equally calibrated stage-blind resampling. EMPF won that combined comparison in 11 of 17 fits. [Calibration methods and interval export](analysis/coverage_calibration_v2_20261120/README.md)

The generated cells also differed in how PCs vary together. A correction estimated on training donors reduced classifier AUC from 0.849 to 0.705 on average. Applying it to the first 30 SD coordinates of the mixed readout reduced the uncalibrated combined interval score from 0.865 to 0.847 on average, with gains in 14 of 17 fits. These follow-ups score summaries from 37 recurring development donors. Independent donor validation is still open. [Covariance study and interval export](analysis/c2st_20261120/README.md)

## Related studies

The [donor-grouped SEA-AD reanalysis](paper_watch/notes/seaad_donor_inference.md) repeated all nine prespecified runs on the original cohort. None of the three readouts passed its all-seed criterion. The [Perez three-gene benchmark](paper_watch/notes/perez_alcantara_genotype.md#measured-three-gene-results) recovered the direction of the genotype-associated shift, while same-dosage empirical sampling gave lower energy distance in each of the six seed–dosage comparisons.

- A condition-aware EMPF residual detected swapped spreads in the synthetic probe. Its trained model had lower held-out SD coverage in both tested SEA-AD folds, each tested with one seed. [Residual study](https://github.com/difflabai/alz-perturb-gan/pull/28)
- Adding an off-PC critic block produced inconclusive changes in held-out PPARG and 16-gene-block RMSE. [PPARG critic study](https://github.com/difflabai/alz-perturb-gan/pull/29)
- A donor random effect missed the declared improvement criterion on two folds and two seeds at 10,000 updates. The sign of the SD score difference reversed between seeds. [Donor random-effect study](https://github.com/difflabai/alz-perturb-gan/pull/34)
- The [EMPF query study](https://github.com/difflabai/alz-perturb-gan/pull/25) revisits stage contrasts on the selected fold 0/seed 0 fit. The published biology report uses five frozen 0.9.7 fits.
- The HypoAD comparison scored ten donors. A three-fit ensemble gave AUROCs of .667, .583 and .542 across the three splits. The DAM-program score remained the strongest arm on average. [HypoAD analysis](https://github.com/difflabai/alz-perturb-gan/pull/17)
- The [NeuroKO benchmark](docs/neuroko-40k/index.html) compares ParticleGAN releases on a separate neuronal dataset. The [paper-watch index](paper_watch/README.md) links to its readouts and the cohort-specific microglia studies.

## Run the checks

From the repository root, with the research interpreter:

```bash
PY=/mnt/nvme/ai/conda/anaconda3/bin/python3
# Default application tests in tests/. Select paper_watch/tests explicitly to run research readouts.
# Missing optional packages, data and workspace paths are skips with reasons
# (tests/README.md). The isolated ParticleGAN 0.10.0 release is found automatically.
$PY -B -m pytest -p no:cacheprovider
# EMPF wide-width probe alone (frozen 0.10.0 release; 2 expected failures are by design):
$PY -B -m pytest -p no:cacheprovider tests/test_empf_conditional_probe.py
# Read-only GPU0 calibration binding tests (this workspace only):
$PY -B -m pytest -p no:cacheprovider runtime
# Published report consistency:
$PY -B scripts/report/build_report.py --check
# Analysis index freshness:
$PY -B scripts/hygiene/index_analysis.py --check
# Interpreter against the pinned research recipe:
$PY -B scripts/check_env.py envs/microglia-research-py311.txt
```

The legacy smoke tests run with `pytest -m legacy_pg080` and need ParticleGAN
0.8.x ([envs/legacy-pg080.txt](envs/legacy-pg080.txt)). CPU-only GitHub
Actions checks are defined in
[.github/workflows/checks.yml](.github/workflows/checks.yml); they use no data,
checkpoints or GPU. They run on pull requests, on pushes to `main` and
`research/calibration-optimization`, and on manual dispatch.

## Reading order

1. This page.
2. [README.md](README.md): the project, the default and the frozen report findings.
3. [analysis/default_empf_20261117/README.md](analysis/default_empf_20261117/README.md): runtime setup and checkpoint paths.
4. [analysis/coverage_empf_20261117/README.md](analysis/coverage_empf_20261117/README.md) and [analysis/coverage_empf_confirm_20261120/README.md](analysis/coverage_empf_confirm_20261120/README.md).
5. [analysis/particlegan_review_20261117/README.md](analysis/particlegan_review_20261117/README.md).
6. [analysis/INDEX.md](analysis/INDEX.md) and [docs/LEGACY_LAYOUT.md](docs/LEGACY_LAYOUT.md) to find older records.
