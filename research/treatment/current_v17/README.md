# Did longer predictions help us find drugs that preserve daily skills?

**We picked galantamine. The benefit looks small.** Thinking scores improved relative to placebo in all three trials we matched. For people with mild to moderate Alzheimer’s dementia, each trial left open whether daily tasks got easier after about six months. A broader review found a 2-point advantage on a 100-point daily skills scale. Nausea was more common with galantamine. Averaging similar trials beat ParticleGAN. [Compare the trials, review and side effects](MATCHED_EVIDENCE.md)

[What changed when we used drug targets?](TARGET_FORECAST.md) We first predicted faster decline on donanemab. The larger study found slower decline.

[What changed when we compared 30 diabetes trials?](MATCHED_REPORTS.md) We found no clear benefit on thinking when we checked the model’s pick against direct testing.

[See the current candidates](https://difflabai.github.io/alz-perturb-gan/#treatment-guide) · [Compare predictions with patient outcomes](MOLECULE_FORECAST.md) · [Compare blood pressure drugs](BLOOD_PRESSURE.md) · [Compare diabetes treatments](DIABETES_CHOICE.md) · [Compare the two settings](FORMULATION_CHECK.md) · [Check the latest release used](RELEASE.md)

**We found no new use for these drugs.** Of 39 medicines, our four picks included both with encouraging results for daily life. **Resveratrol** came first and **galantamine** fourth. Both results came from secondary trial measures. Fourteen drugs still lack a clear comparison.

**Would we trust the other picks? No.** Semagacestat ranked second. At the higher strength in its trial, people lost everyday skills faster. Our search paired ParticleGAN with Google’s CellGemma. With longer answers, ParticleGAN put galantamine fourth instead of fifth with measured tissue. Removing repeated genes changed all four picks. [Check all four](FULL_DECODER.md) · [Earlier ranking](SECOND_GENE.md) · [Five other comparisons](COMPARATORS.md)

**Semagacestat was a bad pick even at the lower dose.** At 100 mg, 121 of 507 left for this reason, versus 51 of 501 on placebo. That’s about **14 more people per 100**. For galantamine and resveratrol, the differences were too uncertain to settle the question. [Check all four picks](COMPLETION.md).

**Galantamine rose from third to first, but the search still found only one of two encouraging results in this test.** One run stopped early. With a proposed fix, ParticleGAN also moved valproate from 23rd to third. We’d set it aside. It showed no overall benefit, and about nine more people per 100 stopped because of adverse events. [Check all four picks and the proposed fix](RANK_TRANSFER.md). [The wider search](PREFERENCES.md) kept galantamine third. Voting across proposals traded it for resveratrol and kept three warnings.

**We found 11 more people stable or better, but only one more who improved.** In a small trial of sodium oligomannate, 42 of 83 improved versus 41 of 83 on placebo. Staying stable matters. Neither this trial nor a larger one showed a clear benefit for daily skills. We couldn’t verify current sales. [See how rivastigmine and galantamine did](RESPONDERS.md).

**We couldn’t predict the benefit reliably.** In 25 more trials, ParticleGAN got the direction right 13 times. Predicting no difference was just as useful. [Plasma exchange with albumin](OUTSIDE.md) stood out in the patient results, but more people left the groups that also received immune globulin. We can’t tell which part helped.

**Neither pick improved daily function clearly.** Out of five drugs the model and measured data picked the same two. Nearly all participants in one trial lacked full follow-up. Two trials favored higher-strength rivastigmine patches on daily activities. The model can’t distinguish doses. [Compare the trials and harms](COMPARATORS.md)

**It caught the direction and missed the size.** We found two overlooked comparisons. At 24 weeks people on donepezil scored about 3½ points better than those on placebo on a 100-point daily skills scale. Our forecasts were under one point. Each study still allowed no difference. In one study, more people left the donepezil group after an adverse event. [Check the trials and our separate galantamine results](DAD.md)

**Yes, in one comparison with placebo.** ParticleGAN and CellGemma picked vitamin E over memantine. A simpler method picked it too. People on vitamin E lost 3.15 fewer points on a 78-point daily activity scale than those on placebo. The direct comparison with memantine was inconclusive. Our pick changed when we entered the form in the capsule. This finding does not support starting supplements. [See the limits and safety concerns](VITAMIN.md)

**Neither showed a clear benefit.** Dapagliflozin ranked third of nine and empagliflozin ranked last. We checked both against thinking tests in people, including results missing from the trial registry. The studies lasted four and twelve weeks. They can’t tell us who stays independent longer. [See what the tests measured](METABOLIC.md)

**ParticleGAN 0.19.1 reproduced all 18 current fits.** Measured cells still gave the more accurate prediction for new donors. [See the errors and run the comparison](RELEASE.md) The tissue profiles from ParticleGAN 0.19.0 matched exactly.

**The latest release fixed the crash and kept all 20 picks.** With every training family available, 11 passed both tau lab checks. A simpler rule found 12. [Check the ParticleGAN 0.19.1 replay](RIDGE.md)

## Did real measurements help the model?

**All 22 positive RNA results came from the same plate.** Five drugs ran on both plates. Using the repeats at 1 µM to estimate how much the plate mattered left only two positive results. Both our combined model and chemistry alone picked four of the original 22 in ten tries. Neither identified a treatment. [What we learned from the repeats](CALIBRATION.md)

**Adding reverse search cost us a lab signal.** Suloctidil fell from second to 340th out of 750. The first five missed every tau signal. In the separate test of daily activities, the new list found the same result with galantamine as the simpler searches. [Which drugs dropped out?](INVERSE.md)

**We ranked all 1,516 drugs and missed every tau signal in our first five.** Our first signal ranked 195th. Using the first lab reading for both tau and cell energy found four in five. Using tau alone gave us five drugs with low cell energy. [Which comparisons did we recover?](EXPANDED.md)

**We still can’t confirm any of our first five picks in two neuron cultures.** Resveratrol ranked third of 52. It passed in one culture at about 6,300 times the average spinal fluid level in a human study. The other result is missing. [See every pick and the exposure gap](SYNAPSE.md)

**Changing the notation changed the answer.** At the average level measured in spinal fluid, resveratrol ranked 14th of 52. Writing the same chemical structure another valid way dropped it to 42nd. The model can’t choose which form to test. [See what changed](RESVERATROL.md)

**Candesartan deserves a closer look for people with high blood pressure and mild cognitive impairment.** Our model and an earlier study both picked it over lisinopril. People on candesartan finished a timed task faster. At a year the groups recalled almost the same number of words, and no clear advantage showed up in daily life. [Check the memory result](MEMORY_PRESSURE.md)

**Two of four picks stayed on every list.** We used the shorter model answer and wrote the same 39 molecules three ways. Nicotinamide stayed first despite no clear daily benefit. Resveratrol stayed near the top. Averaging the three answers brought galantamine back into the first four. [Check all three lists](NOTATION.md) · [Our rounding check](PRECISION.md)

**Our model missed the difference between thinking and daily life.** In 41 trials, using thinking scores to predict daily skills was less accurate than assuming no difference between groups. Nicotinamide ranked first in our shorter cell model test. Its trial showed no clear benefit for daily activities. [Compare three medicines](LINKED.md)

**In six more trials, we missed two warning signs.** Our forecasts slightly favored lanabecestat and an immune globulin product. The trial estimates went the other way, with considerable uncertainty. Thinking scores alone gave us little information about everyday skills. [See where the forecasts failed](OTHER_TRIALS.md)

## Could other drug levels reveal an Alzheimer’s lead?

**No drug passed the gene test at two plausible levels.** We could check 68 pairs of concentrations, but those pairs came from only 11 drugs. Trying other levels added no new drugs. [See every comparison](PLATES.md)

## Did a wider search find a treatment for Alzheimer’s?

**Nine of 20 passed the tau checks, down from 11.** Eleven remained unclear. ParticleGAN proposed 16 extra compounds, including five that passed. A vote changed two picks and left the total at nine. A random forest got 12 passes and seven unclear results. [See the new choices](SIGNED.md)

**Neither familiar tau hit could reach our original top five.** Nifedipine and daunorubicin passed both later checks. No mix of our 16 scores could put either in its group’s top five. Nine other familiar compounds still have unclear results. [What our search could reach](ATTAINABLE.md)

**No confirmed pass in the new top five.** Four results were unclear. The three passes further down the list all had low cell energy in at least two human neuron readings. [See the five choices and the safety checks](PRIOR_USE.md)

## Did repeating the search help?

**Extra training rounds left nine tau results unclear.** ParticleGAN kept 19 of its first 20 compounds. Eleven passed after one or four rounds. A random forest got 12 passes and seven unclear results. No new medicine emerged. [See why nine stayed unclear](ITERATION.md) [What limited the search?](CHOICE.md)

## Can we recognize a drug in a second lab?

**The Alzheimer’s panel helped tell drugs apart in blood.** In a test on 128 drugs, ParticleGAN’s search matched the right drug over a rival 56.2% of the time. A simpler rule got 57.6%. One result depended on the choice of control. It didn’t repeat in the second group of people. [Compare the labs](SPIN.md)

## Did the picks preserve everyday skills?

**We found no new drug for keeping everyday skills.** Both versions of our model picked galantamine. It slowed decline a little on one daily activity scale. A second trial was inconclusive. We missed a weaker clue for resveratrol that needs independent confirmation. [See the four picks and what we missed](EVERYDAY.md)

## Did any drug help people keep everyday skills in two trials?

**No drug passed twice.** Of 17 drugs with a second trial, 15 missed at least one test and two are still unclear. [Compare the 17 pairs](RECOVERY.md)

**Resveratrol rose from 28th to 3rd of 39.** Reading a second gene brought it into the top four with or without ParticleGAN. It fell to 13th when we subtracted the response in reference tissue. [Compare both directions](SECOND_GENE.md)

## Did a drug pass the blood test in all three people?

**Two of 121 compounds repeated a blood RNA change. Neither passed the full test.** One, SGC-CBP30, came close enough to help check how we measure the response. It’s a research tool. [Compare the 121 drugs](BLOOD_DRUGS.md)

## Can a blood test predict whose memory will worsen?

**The blood model picked up differences between people with and without Alzheimer’s. It couldn’t reliably predict who progressed.** We tested that question in 52 people with mild impairment. Adding either model to age and sex made the ordering slightly worse. [Compare diagnosis with later progression](BLOOD.md)

## Did predicting interference help?

**Predicting interference separately gave us 11 clear tau results in 20, up from nine.** The other nine were unclear. The starting rule also got 11. No new medicine emerged. [Compare the tau readings and controls](COMPONENT.md)

## Can fewer living cells explain a promising signal?

**All nine flagged compounds looked good on amyloid. Seven had fewer than half as many surviving cells as the control.** This held across six new chemical families in one donor’s cells. A different lab found a weaker signal in the four compounds it checked. We’d require direct cell counts before trusting these marker changes. [Check the 121 added compounds and the other lab](SURVIVAL.md)

## Could falling tau come with fewer cells?

**We found a reason to double-check falling tau.** Eight compounds had low activity in both bone cells and neurons and a separate survival test. All eight fell below half the control value. They came from just three chemical families. [Compare the cell checks](THREE.md)

## Does the tau result survive the interference check?

**All 20 ParticleGAN picks changed the second tau reading. Only nine clearly passed the control.** Separately, nifedipine passed in six submissions. The neuron tests disagreed on cell health, and the lab amount was well above a measured blood peak. [Check all six readings](RECHECK.md)

## Can a first neuron test tell us which compounds to measure again?

**ParticleGAN found 10 second-test hits in 20 picks. A simple model picked 11.** Six compounds passed all four available readings. None had a verified match to the tested exposure in the brain. [See which six passed all four checks](FIRST.md)

## Which Alzheimer’s gene signals repeat?

**ParticleGAN found 3 repeat gene signals in 20 picks. The first reading found 5.** Just 22 of 1,272 compounds were tested within the estimated blood limit. None of those 22 passed both readings. [See which signals disappeared](RETEST.md)

## Why did 80% accuracy in pairs produce no hits in the first 20?

**The paired model missed all 13 drugs that lowered the tau ratio while keeping cell energy above our cutoff.** It got 80% of pairs right. The closest match ranked 11th in its group, and we had only five places per group. [Compare the model with simpler options](PAIRED.md)

## Which drug caused which change?

With untreated cells from the same study, CellGemma matched 66% of the gene changes to the right drug. With the ParticleGAN brain profile it got 45%. No treatment moved up. [See the drug comparison](PREDICTIONS.md)

## Did the Alzheimer’s picks help memory or everyday function?

Galantamine was the one positive small molecule in this test. Three methods all found it. Slower decline appeared in two donanemab trials too, outside that model’s scope. We haven’t identified a new treatment. [Read the trial comparison](TRIALS.md)

## Can we tell which changes in tau need a second look?

**ParticleGAN went from four warnings to seven in 20 checks. Cell counts found eleven.** The best starting rule found eight. We’d keep measuring how many neurons survive before treating lower tau as good news. [Compare all the rules](CONTROLLERS.md)

## Did the two Alzheimer’s signals repeat together?

**[One compound cleared both early cell tests out of 1,056. It missed the follow-up.](AMYLOID.md)** Chemical similarity found three of the 17 compounds that passed our amyloid and cell checks in 20 choices. ParticleGAN found none.

## Neuronal responses identify a molecule more often than its useful dose

[Did it hold up in Seattle?](SEATTLE.md) · [Run the current model](RELEASE.md#run-the-current-training-comparison) · [What fixed the shared model?](LABELS.md) · [What changed with the release defaults?](DEFAULTS.md) · [ParticleGAN 0.19.0 refit](RELEASE.md) · [Did the new recipe help?](UPGRADE.md) · [Full RNA reconstruction](FULL_RNA.md) · [Held-donor errors outside the fitted genes](recon_summary.csv)

**CellGemma distinguished saracatinib from other molecules in 27/27 comparisons, but matched the right concentration in just 9/27.** All three concentrations have the same number of repeats. Picking one concentration for every saracatinib run also gives 9/27. No RNA ranking separated all functional controls from the injury examples. Keep the [electrical question](../README.md) at 2 and 5 nM open.

[Separate fits](SEPARATE.md) recovered the group difference. Direct means still did better in all three held folds. With longer outputs the new ranking put a neurite injury example first. [Training control and minimal reproducer](CONTROL.md)

## What the models learned

We selected 32,860 cortical L2/3 excitatory neuron nuclei from 540 people in the [PsychAD dataset](https://cellxgene.cziscience.com/collections/84ce6837-548d-4a1f-919f-0bc0d9a3952f). Each held fold has 98 cases and 82 controls. Cells contribute to the donor's aggregate. Nested samples, prompts and random seeds never add donors. See the [study plan](PROTOCOL.md), [selection hash](receipt.json) and [splits](splits.csv).

At 3,000 updates the six new ParticleGAN models predicted only 2.4% to 4.1% of the training case-control difference in standardized principal components. Seed agreement within fold ranged from −0.32 to +0.21. The empirical training direction had cosine 0.93 to 0.97 with the held-out difference. Strong agreement on diagnosis can reflect confounding as well as biology. These are observational tissue samples.

| Approach | Updates | Held-out energy, lower is better | Mean gap error | Cosine with held-out gap |
| --- | ---: | ---: | ---: | ---: |
| Pool diagnoses | — | 1.897 | 1.030 | Undefined |
| Direct training means and empirical distributions | — | 1.869 | 0.345 | 0.944 |
| Unified v17 | 750 | 1.930 | 1.017 | 0.423 |
| Unified v17 | 1,500 | 1.927 | 1.017 | 0.457 |
| Unified v17 | 3,000 | 1.924 | 1.021 | 0.289 |

[Learning curves](learning.csv) · [Held donor errors](diagnostics.csv) · [Separation before scaling](separation.csv) · [Seed comparisons](agreement.csv) · [Six trained generators](fit/)

## Can the ranking separate the controls?

We held out each prompt’s donors from its reference and compared 15 nominal drug exposures at a 320-token limit. Among 135 active outputs, 133 matched the same molecule across seeds and 107 the same molecule and dose. All 153 sequences including blanks reached the cap. The median active prediction contained 153 distinct recognized genes. These results use partial sequences.

| Direction | Favorable vs adverse pairs ordered correctly | Highest-ranked adverse example |
| --- | ---: | --- |
| Raw donor mean | 6/12 | Ouabain at 5 µM |
| Mean in training PCs | 8/12 | Atorvastatin at 20.2 nM |
| Unified v17 | 6/12 | Atorvastatin at 20.2 nM |

The three controls have different functional endpoints and the four adverse examples have different exposures, mechanisms and uncertainties. The [comparison](guardrails.csv) tests a proposed decision rule. This small panel cannot estimate a clinical effect or toxicity rate. No exposure beat both blanks across all folds, seeds and references.

Nifuroxazide at 5 µM ranked first by v17 and second on both direct references. The same molecule previously passed the [tau confirmation](../../../paper_watch/treatment_harms/REPEAT_HITS.md) but missed the [amyloid and miR-132 rules](../mir132/README.md). A [mouse exposure study](https://pubmed.ncbi.nlm.nih.gov/36297506/) failed to support exposure in an intact brain. It has no demonstrated human neuronal benefit at an attainable free concentration here. Do not promote it on these projections.

[All 15 decisions](decision.csv) · [Per-seed scores](drug_scores.csv) · [Blank adjustments](drug_pairs.csv) · [Identity test](retrieval.csv) · [Saved sequences](draws/)

## Does letting CellGemma finish change the decision?

At an 8,192-token allowance all 153 original prefixes were preserved. Another 68 outputs still hit the limit. The median number of distinct recognized genes per active response rose from 153 to 2,174. Across the full panel, exact exposure matches changed from 107/135 to 106/135. Same-molecule matches changed from 133 to 125.

All 27 saracatinib responses again identified the molecule. The correct concentration was recovered 5/9 times at 2 nM, 4/9 at 5 nM and 5/9 at 10 nM. **None reached the required 6/9.** Together these give 14/27 versus 9/27 originally. As an exploratory check we permuted the three concentration labels separately within each fold and seed, fixing one seed's naming in each fold. We recomputed the best match against the full panel each time. Of 46,656 relative assignments, 2,520 gave at least 14 hits on the long outputs. The short-output count was 25,129 at or above nine. The draws have related prompts and the same human profiles. Treat these fractions as a check on label specificity.

The longer predictions ordered 7/12 favorable versus adverse pairs using the observed direction, 6/12 on empirical components and 8/12 on v17. The top v17 exposure changed from nifuroxazide to memantine. The 10 nM saracatinib exposure ranked second by v17 and 12th on the raw direction. It cleared both blank predictions in only one of nine batches on v17. No dose or ranking rule qualified.

[Prefix checks](prefix.csv) · [Exposure decisions](long_decision.csv) · [Favorable and adverse controls](long_guardrails.csv) · [Dose permutation](dose.csv) · [All assignments by number correct](dose_distribution.csv) · [Long draws](extended/draws/)

## Replay

Run in this directory. Obtain the public data with `python -B census_slice.py /path/to/data` in the [separate Census environment](census-requirements.txt). Input and source hashes are checked on the selected data, so HDF5 container layout does not need to be identical. Keep the individual data locally. For the following use [the treatment environment](../requirements-0.19.0.txt), including ParticleGAN 0.19.0 and the [explicit ALZ v17 recipe](../formulation.json). The [archived recipe](../formulation.source.json) retains the original release. The current runner checks 0.19.0 on entry. The CellGemma comparison uses the pinned model and decoder in [generate.py](../generate.py).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B test_condition.py
python -B inputs.py /path/to/data
python -B v17.py /path/to/data
python -B diagnose.py /path/to/data
python -B separation.py /path/to/data
python -B drugs.py
python -B extend.py --check
python -B drugs.py --long
python -B dose.py
```

To fit from scratch, use `--force` on the training command in a separate checkout. The existing generators are loaded and replayed by default. For new GPU predictions run `python -B ../generate.py --device cuda:0 "$PWD"` with an empty draws directory. A longer generation check uses `python -B extend.py --device cuda:0` followed by `python -B drugs.py --long --write`. The original 320-token runs are retained for comparison.
