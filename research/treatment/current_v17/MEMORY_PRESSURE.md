# Candesartan or lisinopril when memory is already a concern?

**Keep candesartan on the research list for people who need blood pressure treatment and have mild cognitive impairment.** In a 176-person trial it had fewer withdrawals for side effects and a better result on a timed thinking task. At one year the groups recalled **7.77 and 7.75 words out of 12**. Daily activities showed no clear advantage. We found no basis here to change a prescription or to treat or prevent Alzheimer’s disease.

**Our result** was to test whether our model could make this choice and whether the evidence supports it. ParticleGAN with Google’s CellGemma picked candesartan. So did the simpler model and an earlier pilot study. The choice flipped when we hid the names. The trial leaves our memory question open.

![In CALIBREX, the candesartan group started lower on a word test. A year later the adjusted averages were 7.77 words with candesartan and 7.75 with lisinopril. More people left the lisinopril group.](../../../docs/memory.svg)

[What we decided to test](MEMORY_PRESSURE_PLAN.md) · [Frozen predictions](https://github.com/difflabai/alz-perturb-gan/commit/167f7c6f2c4c3c57ac95ade92f9e5c591aec6575) · [Comparison table](memory_pressure/visits.csv) · [Source data](memory_pressure/registries.csv)

## What follows from the clinical results?

[CALIBREX](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2769104) randomized people with hypertension and mild cognitive impairment. The study used masked oral candesartan or lisinopril with other blood pressure medicines as needed. Blood pressure was similar between groups. The trial measured thinking, memory and everyday tasks for a year. It did not show that either drug prevents dementia.

| What matters | Candesartan at one year | Lisinopril at one year | What the study found over time |
|---|---:|---:|---|
| Retention of learned words | 82.71% | 79.47% | The candesartan group started 4.65 points lower. The estimated change favored it by 5.13 points per visit (95% interval 0.73 to 9.52). |
| Words recalled after a delay | 7.77 | 7.75 | A lower starting score, then a gain of 0.41 words per visit relative to lisinopril (0.02 to 0.79). |
| Timed switching between letters and numbers, after subtracting the simpler task | 87.23 seconds | 111.37 seconds | Faster on candesartan. The change favored it by 14.32 seconds per visit (4.49 to 24.16). |
| Second test of planning and attention | 0.07 | 0.25 | No clear advantage over time (−0.03, −0.08 to 0.03). |
| Everyday activities | 8.01 | 7.82 | No clear advantage (0.01, −0.12 to 0.14). |

These are **adjusted** estimates. We checked the [registry](https://clinicaltrials.gov/study/NCT01984164?tab=results) against [Supplement 2, eTable 5 and its footnotes](https://pmc-oa-opendata.s3.amazonaws.com/PMC7411539.1/jamanetwopen-3-e2012252-s002.pdf). The trial team modeled change across visits using visit numbers. The slope answers how the groups changed relative to each other. The gap at one year answers where they ended. The estimates come from different model summaries. The slope times two need not equal the change in the displayed gap.

Memory was secondary. For the two registered executive tasks, our Holm adjustment gave P = 0.008 for the baseline-adjusted timed task and 0.31 for the EXAMINER composite. The registry’s timed-task slope before that baseline adjustment was −13.6 seconds (−23.6 to −3.7, reported P = 0.008). Using that P gives adjusted P = 0.016. The separate part B result and memory tests do not add independent trials.

## How much could the missing visits matter?

**77 of 87** on candesartan and **64 of 89** on lisinopril finished. Each registered memory result lists the full analysis group and the standard error of a fitted mean. Neither gives the number of raw final scores and their spread. We could not run the planned comparison of observed means. We left **both choices unresolved**.

We calculated how fragile the adjusted gap would be **if** these were the means of everyone who finished and all nonfinishers were missing.

* A shortfall of 8.19 retention points in the people who left candesartan and an equal excess in people who left lisinopril would erase the 3.24-point gap. With no change on candesartan, an average of 91.00% among missing lisinopril users alone would suffice.
* Allowing any retention from 0 to 100% gives gaps from −12.03 to +27.55 points. Retention is the delayed score divided by the best learning score. It can exceed 100%. Allowing 12 of 12 after learning one word widens this to −321 to +154. With zero learned the ratio is undefined.
* eTable 1 gives the **baseline** gaps between people who left and those who completed. Applying those gaps to the missing final scores leaves only +1.50 points of retention and switches delayed recall from +0.02 to −0.16 words. It still leaves the timed task 22.0 seconds faster. Erasing that gap with opposite, equal shifts would take about 61 seconds on either side. Both the registered 0 to 300 range and a −300 to 300 range allow reversal.

These are [conditional scenarios](memory_pressure/scenarios.csv), not measured scores or confidence intervals. A second check ignores withdrawals and varies the unknown correlation between the two fitted means. For the retention gap alone to exclude zero under a normal approximation would require correlation above 0.877. We have no basis to assume it. [Calculation](memory_eval.py)

## How often did people have to stop?

The [trial flow diagram](https://pmc.ncbi.nlm.nih.gov/articles/PMC7411539/#zoi200465f1) and registry agree. Of 35 withdrawals, **5 of 87 versus 19 of 89** were for adverse events. That is 15.6 fewer per 100 on candesartan. The paper’s narrative calls all 10 versus 25 adverse-event withdrawals. We used the reasons listed in both detailed sources. The [exact odds ratio](memory_pressure/harms.csv) for withdrawing for a side effect is 0.23 (0.06 to 0.67). Cough affected 7 versus 24, rash 8 versus 1, dizziness 15 versus 14, and falls 3 versus 1. No deaths or serious events were recorded in either arm. Individual harms are descriptive and the numbers are small. [People and follow-up](memory_pressure/flow.csv)

Do not extend this comparison to people with normal blood pressure. [CEDAR](https://doi.org/10.1093/braincomms/fcac270) compared candesartan with placebo in 77 people with prodromal Alzheimer’s and no hypertension. **16 of 38 versus 4 of 39** had a low blood pressure reading, with symptoms in 4 versus 1. Delayed recall at one year was 5.10 versus 5.39 words. The paper reported an exploratory timed-task signal and no clear everyday benefit. The [registry](https://clinicaltrials.gov/study/NCT02646982?tab=results) describes a global dementia score but the baseline values resemble the paper’s sum of boxes. We do not interpret its magnitude. [All three studies](memory_pressure/registered.csv)

The earlier [AVEC pilot](https://pmc.ncbi.nlm.nih.gov/articles/PMC3608194/) found faster Trail Making B on candesartan and slowing on lisinopril. It supplied the simple prior. Only 9 of 20 and 11 of 18 finished those arms. A [recall result](https://clinicaltrials.gov/study/NCT00605072?tab=results) has an immediate-recall title and a delayed-recall description. We left it ambiguous. Its P = 0.87 covers three groups including hydrochlorothiazide.

## Did ParticleGAN give us a better choice?

We used the [verified ParticleGAN 0.19.1 runs](RELEASE.md) for the Alzheimer’s cell profile. We checked the exact active structures separately from the oral precursors. We ran 108 distinct inputs twice, including the blank and a previous telmisartan prediction. The original inputs reproduced exactly. Each of 21 scoring variants used the same single slot. They share data. Only the registered combination is the main prediction.

| Information given to CellGemma | With names | With the word “compound” |
|---|---|---|
| Both at 1,000 nM | Candesartan | Lisinopril |
| Both at 5 nM | Lisinopril | Lisinopril |
| 5 nM candesartan, 200 nM lisinopril | Lisinopril | Lisinopril |

At 1,000 nM the ParticleGAN score favored candesartan by 0.00628. Using the measured profile directly gave a similar 0.00673. The compressed profile agreed, as did both sets of probability samples. Changing inputs changed the winner. **No advantage over the pilot.** These scores estimate a molecular response. They do not measure how much active drug reaches the brain or how a person will do. The plasma values are approximate separate benchmarks, not dosing instructions. [Exposure sources](MEMORY_PRESSURE_PLAN.md) · [All choices](memory_pressure/choices.csv) · [Name checks](memory_pressure/sensitivity.csv)

## Do related drugs tell the same story?

Our model also picked losartan over lisinopril at 1,000 nM. At estimated plasma levels it picked lisinopril over losartan but preferred losartan’s active metabolite. We checked public data from two US surveys of people aged 60 or older with hypertension. These were separate comparisons of existing users. There were too few candesartan users for the direct question.

| Difference after weighting | New reported cognitive difficulty per 100 in MEPS | Words recalled out of ten in NHANES |
|---|---:|---:|
| Losartan minus lisinopril | +0.43 (−1.15 to +2.01) | −0.24 (−0.72 to +0.24) |
| Receptor blockers minus ACE inhibitors | −0.11 (−1.31 to +1.10) | +0.05 (−0.31 to +0.40) |
| Classes after removing those two drugs | −1.11 (−3.80 to +1.59) | +0.37 (−0.32 to +1.07) |

The direct survey pairs included 1,642 versus 3,485 people in [MEPS](memory_pressure/limitations.csv) and 155 versus 409 in [NHANES](memory_pressure/recall.csv). The MEPS difference changed sign across periods. For new need for daily help it was +0.45 per 100 (−0.76 to +1.67). All four [primary survey tests](memory_pressure/surveys.csv) had adjusted P = 1. The last row is a sensitivity check. We used [MEPS](../follow_up_groups/PLAN.md) and [NHANES](../survey_exams/PLAN.md) adjustment and balance rules. Background risk and reasons for taking a medicine can still differ. The people in these surveys did not have to have Alzheimer’s. These comparisons cannot show that one drug caused a change.

The model’s preference for telmisartan over ramipril or its active form also has no clear support for protecting cognition in [ONTARGET](https://pubmed.ncbi.nlm.nih.gov/20980201/). In people at high cardiovascular risk, cognitive impairment had an odds ratio of 0.90 (0.80 to 1.01) versus ramipril.

**What would change the decision?** Recover actual final memory scores by arm, how many people completed each test and follow-up after stopping. Reconcile the reporting discrepancies. A longer independent comparison among people with high blood pressure and early impairment would need both memory and everyday function, along with blood pressure symptoms, falls, kidney function, potassium and reasons for stopping. A faster timed task alone would not justify calling this an Alzheimer’s treatment.

## Replay the checks

Use the [current environment](RELEASE.md) from this directory. The small aggregate tables and saved model outputs are here. The raw public records and individual survey rows stay out of Git. We transcribed [eTable 5](memory_pressure/paper.csv) and the relevant means in [eTable 1](memory_pressure/initial.csv) from the supplement linked above (SHA-256 `58fecde16f3067f7d4ca5dd5a49889c05a1568360ca4f519cb0b75d20d44472a`).

```sh
export PYTHONPATH=..:../trial_effects
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B memory_panel.py --check
python -B memory_infer.py --check
python -B memory_rank.py --check
python -B memory_eval.py --check
python -B -m unittest test_memory_pressure
```

To check the extraction, set `CAL` to a cache directory. Set `MEPS` and `NH` to the local caches from the two survey projects. For a full model replay, use the pinned CellGemma snapshot in `GEMMA` and the [release wheel](RELEASE.md) in `W`.

```sh
python -B memory_records.py "$CAL" --fetch --check
python -B memory_trials.py "$CAL" --check
python -B memory_surveys.py "$MEPS" "$NH" --check
python -B memory_panel.py --model "$GEMMA" --check
python -B memory_infer.py "$GEMMA" --wheel "$W" --check
```
