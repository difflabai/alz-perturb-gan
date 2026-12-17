# Did the nilotinib dose change who had a serious event?

**We’d keep nilotinib low on the list.** It didn’t clearly preserve daily skills in the Alzheimer’s trial. In a Parkinson’s trial, more people on the higher dose had a serious event. The difference is uncertain.

![Nilotinib for Parkinson’s disease. People with at least one serious event, 3 of 25 on placebo, 5 of 25 at 150 mg and 9 of 25 at 300 mg.](../../../docs/shared-placebo.svg)

[Find all 193 medicines](medicines.csv) · [Compare the doses](results.csv) · [Check our work](REPLAY.md)

## How many people were affected?

The published event counts were 4 on placebo, 6 on the lower dose and 12 on the higher dose. We went back to the safety tables. Those reports came from 3, 5 and 9 people. The same 25 people on placebo were the comparison for both doses.

| Trial and outcome | Placebo | Lower dose | Higher dose |
|---|---:|---:|---:|
| [Parkinson’s trial · 15 months](https://clinicaltrials.gov/study/NCT02954978?tab=results) | 3 of 25 | 5 of 25 at 150 mg | 9 of 25 at 300 mg |

The [Parkinson’s study](https://jamanetwork.com/journals/jamaneurology/fullarticle/2757499) treated people for a year and followed them for another three months. The [individual event rows](parkinson_events.csv) sum to 4, 6 and 12 events. The registry gives the number of people separately. It also lists one report of amnesia in the lower dose group and none in the other two. The overall totals include other diagnoses and cannot show whether the drug harmed memory.

The highest dose compared with placebo gave a difference of +24 percentage points. The interval for this one contrast is +0.1 to +45.0. Allowing for all three comparisons widens it to −5.2 to +49.0. In the [separate Alzheimer’s trial](../nilotinib/README.md), both groups needed more help after a year.

## What changes when we compare the amounts directly?

| Higher dose minus lower dose | Difference in percentage points | 95% interval | Allowing for all three comparisons |
|---|---:|---:|---:|
| 300 mg vs 150 mg | +16.0 | −8.8 to +38.4 | −14.0 to +42.7 |

The last column covers both doses against placebo and the higher dose against the lower one for the same outcome. An interval spanning zero leaves room for a difference in either direction. Each study has one placebo group. We used it once for the group count and left it out of the direct comparison of the two amounts.

Nilotinib still needs two gene readings. This trial cannot answer whether people with Alzheimer’s retain everyday skills. The separate Alzheimer’s study found no clear benefit on that measure.

## Which gaps could we fill?

Of 183 medicines missing lab results, **26 had at least two drug amounts we could compare** for serious events in 38 trials. Zolmitriptan gained an overall serious event comparison in a short migraine trial.

| Medicines with incomplete lab results | Earlier searches | Added here | Total |
|---|---:|---:|---:|
| Overall serious events vs placebo | 104 | 1 | 105 |
| Selected events related to the disease | 23 | 3 | 26 |

Amantadine, mexiletine and nilotinib each gained a memory, thinking, amnesia or dementia report in this comparison. A report alone cannot show whether a medicine works. The second row includes the [older event pairs and two-group search](../trial_events/README.md). A medicine can appear in both rows.

We could compare doses for imatinib, midodrine, nilotinib and zolmitriptan among the 16 [lab follow-ups](../active_parent/README.md). Celecoxib was the only drug on the first ParticleGAN lists in this comparison. The [later ParticleGAN run](https://difflabai.github.io/copd-perturb-gan/searches/#differences) chose nilotinib for a lab test. The version using measured cells chose duloxetine.

These are group assignments from published research. They tell us neither how much active medicine reached the tissue nor what anyone should take. No lab result, prediction or missing value changed. [Study groups](arms.csv) · [Coverage](coverage.csv) · [Project report](https://difflabai.github.io/alz-perturb-gan/#shared-placebo)
