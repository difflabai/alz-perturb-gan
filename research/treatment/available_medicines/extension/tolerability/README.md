# What changes when we count each symptom?

**Tolerability could change the treatment decision in all three diseases.** In Alzheimer’s disease, record digestive symptoms and weight alongside daily function. In COPD, measure actual weight change and whether people can keep taking the medicine. After a fracture, compare the burden of a short reaction to an infusion with the difficulty of continuing an oral treatment. None of the new uses cleared the [original criteria](../../PLAN.md).

[Every flagged term and its trial](RESULTS.md) · [Resveratrol](RESVERATROL.md) · [Plan and prior knowledge](PLAN.md) · [Main review](../../README.md)

## Which observations matter most?

All differences below are **people affected per 100**, first treatment minus comparator. Details and unadjusted 95% intervals are in the [results table](RESULTS.md). These are observed event rates. Events can arise from disease, treatment, background illness or how events are collected.

| Decision | What the trial counts add |
|---|---|
| **How to compare affordable Alzheimer’s drugs** | In [a long galantamine trial](https://clinicaltrials.gov/study/NCT00679627?tab=results), 85/1,024 vs 24/1,021 people reported nausea, **+5.95**. A [second comparison](https://clinicaltrials.gov/study/NCT00814801?tab=results) at 24 mg gave +10.82. [Donepezil 23 vs 10 mg](https://clinicaltrials.gov/study/NCT00478205?tab=results) gave **+8.34** for nausea and **+6.38** for vomiting, alongside [the same mean change in daily function](../../AD.md). These studies cannot tell us which standard treatment is easier to continue. Match patient costs and follow-up, and keep measuring people after they stop. See the [galantamine](https://www.dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=56f365e5-0a23-4f69-e054-00144ff8d46c) and [donepezil](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=37fc6638-4a63-4582-a64c-3525f8ed7ef2) labels. |
| **Whether to repeat the resveratrol experiment** | [Diarrhea](RESVERATROL.md) affected 26/64 vs 7/55, **+27.90**. The entire digestive category differed by +9.46. The signal for preserving daily skills is uncertain, weight loss needs checking and the product on a shelf may differ. Check the source data first. |
| **Whether nicotine patches preserve function in mild impairment** | In [MIND](https://clinicaltrials.gov/study/NCT02720445?tab=results), dizziness affected 29/171 vs 8/176, **+12.41**. The registry records 37 episodes in the 29 people. The [functional and memory comparisons](../FUNCTION.md) offer little support. Smoking cessation is a separate question. |
| **Which COPD treatments people can continue** | In [M2-124](https://clinicaltrials.gov/study/NCT00297102?tab=results), [M2-125](https://clinicaltrials.gov/study/NCT00297115?tab=results), [REACT](https://clinicaltrials.gov/study/NCT01329029?tab=results) and [RE²SPOND](https://clinicaltrials.gov/study/NCT01443845?tab=results), the excess recorded with weight decrease on roflumilast was **+8.78, +5.82, +5.89 and +5.43**. All four differences survived the full search. A coded symptom and a measured fall of a given percentage of body weight are different outcomes. [Prescribing information](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=93d72a99-64dc-4fde-a5b8-78331fa60787) distinguishes them. Compare sustained use, exacerbations requiring treatment and admissions alongside these harms. |
| **How to deliver fracture prevention** | In [postmenopausal women](https://clinicaltrials.gov/study/NCT00404820?tab=results) given zoledronic acid vs alendronate, flu-like illness affected 132/408 vs 5/194, **+29.78**. Indigestion affected 3/408 vs 14/194, **−6.48**. The primary outcome concerned bone turnover. In [men with osteoporosis](https://clinicaltrials.gov/study/NCT00439647?tab=results), fever and muscle pain were more frequent vs placebo. [The label](https://www.dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=5a9b3737-9ce6-4a89-b76e-6aab79eba9cf) describes acute reactions. Measure duration, severity, completed treatment and subsequent clinical fractures together. |

The [other flags](RESULTS.md) include nausea with varenicline, swelling with rosiglitazone and fewer cough reports with candesartan than lisinopril. A lower incidence can reflect a comparator’s adverse effects. For [MACRO](https://clinicaltrials.gov/study/NCT00325897?tab=results), a flare in the table of other events affected 185/570 vs 244/572. The [trial’s treated-flare analysis](../../COPD.md) included 317/558 vs 380/559. Outcomes overlap and use different definitions. Counting the two as independent replications would inflate the evidence.

## How much survived the search?

The [first review](../../README.md) and [extension](../README.md) specified 75 treatment comparisons from 68 registrations. **72 comparisons in 65 registrations** had at least one term with counts and denominators for both groups. Of 9,707 term comparisons, 8,134 were serious and 1,573 came from the registry’s other event tables. A row is one term, one seriousness category and one treatment pair. Multi-arm studies can contribute multiple rows for the same term.

| Filter | Rows retained |
|---|---:|
| Unadjusted two-sided Fisher P below 0.05 | 146 |
| Holm-adjusted P below 0.05 within each pair | 40 in 23 pairs |
| Within-pair adjustment and [size threshold](PLAN.md) | 24 increases and 5 decreases |
| Holm-adjusted P below 0.05 across all 9,707 | 24 |
| Full-search adjustment and size threshold | 18 increases and 1 decrease |

All 40 were in the **other** category. Serious outcomes can be rare, and many comparisons were small. Zero serious terms passing this screen provides little reassurance. Previously reported harms, including [acute kidney injury](../../PRESSURE.md), remain relevant. This search tests individual event terms. It does not repeat or replace the separate checks on **any** serious event, withdrawal or death.

The resveratrol question arose from seeing the diarrhea counts before this analysis. We [recorded the methods](PLAN.md) before searching all the other trials together. The findings are exploratory. Adjustment cannot repair selective reporting of events, inconsistent definitions, incomplete observation, competing death or prior selection of trials.

## Where do the numbers come from?

* We used the [same](../../groups.tsv) [assignments](../groups.tsv) for safety as in the preceding reviews. We [checked](../../adverse.py) the protocol and results hashes, 27 previously extracted event counts and available serious-event totals. In [terms.csv](terms.csv), `index` is zero-based within `seriousEvents` or `otherEvents` in the [ClinicalTrials.gov API](https://clinicaltrials.gov/data-api/api). We retain the original order, even for repeated names. [Selected labels](labels.csv) allow the main results to be read offline.
* The [registry definitions](https://clinicaltrials.gov/policy/results-definitions) allow a frequency threshold for reporting other events. **43 of the 73 mapped pairs used 5%**. A term can qualify in another arm. Missing terms, zero counts and absent categories mean different things. A low-frequency harm may not be visible.
* We compare affected **people** divided by the recorded people at risk for that term. Both episode counts were present in 3,412 rows. In 488 of these, one or both groups had more episodes than people affected. We never infer unique people from episodes or sum across symptoms. A [BLOCK COPD](https://clinicaltrials.gov/study/NCT02587351?tab=results) chest pain row has only one arm’s episode count. Each arm recorded one person affected.
* We compute [unadjusted Newcombe intervals](../../counts.py) alongside exact two-sided Fisher tests. Each pair’s correction includes both seriousness categories, including rows with no events in either group (962 across the search). Holm orders P values and multiplies each by the number of hypotheses still under consideration, enforcing nondecreasing adjusted values up to one. We also apply that calculation to all rows as one family. The procedure permits dependence. It cannot give a valid risk comparison if the underlying denominators or observations are wrong.
* The [size threshold](PLAN.md) was one affected person per 100 for a serious event, five for other events, in either direction. We use the point difference and the within-pair adjusted test. We report [all 40](RESULTS.md), including the 11 smaller differences. An unadjusted interval excluding zero can accompany a failed adjusted test.

## What was missing or inconsistent?

| Study | Check |
|---|---|
| [Early tiotropium](https://clinicaltrials.gov/study/NCT01662986?tab=results) and [Lung VITAL](https://clinicaltrials.gov/study/NCT01728571?tab=results) | Safety data refer to 39 vs 39 in just one trial of a pooled pair and 12,927 vs 12,944 in the parent trial, respectively. The efficacy populations were 54 vs 73 and 995 vs 982. We kept the original exclusions. |
| [Memory XL](https://clinicaltrials.gov/study/NCT00903695?tab=results) | Totals of zero among 8 and 2 people. Neither category has individual terms. [CALIBREX](https://clinicaltrials.gov/study/NCT01984164?tab=results), [CEDAR](https://clinicaltrials.gov/study/NCT02646982?tab=results), [metformin](https://clinicaltrials.gov/study/NCT00620191?tab=results), [amoxicillin with clavulanate](https://clinicaltrials.gov/study/NCT00495586?tab=results), [cilostazol](https://clinicaltrials.gov/study/NCT01409564?tab=results) and [elderberry](https://clinicaltrials.gov/study/NCT02414607?tab=results) also list no individual serious terms and report zero affected. |
| [DHA](https://clinicaltrials.gov/study/NCT00440050?tab=results) | Three serious terms use **214 vs 164** despite full safety totals of 238 vs 164. The [paper, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC3259852/#T2) lists 214 treated participants with any event and computes deaths using 11/238 vs 4/164. The [two calculations](dha.csv) give +2.70 vs +2.18 deaths per 100. Both intervals include zero, as do both calculations for blood clots. We retained the posted denominators for the main search. |
| [RE²SPOND](https://clinicaltrials.gov/study/NCT01443845?tab=results), [VITAL](https://clinicaltrials.gov/study/NCT01169259?tab=results) and [TRAVERSE](https://clinicaltrials.gov/study/NCT03518034?tab=results) | Ten more [term denominators](denominators.csv) differ from safety totals. Many match sex-specific populations. Cervical radiculopathy unexpectedly uses the same subgroup size as ovarian cancer. The TRAVERSE diabetes row uses 2,596 vs 2,602 instead of 2,601 vs 2,603. We have no basis for filling in the omitted observations. |
| [Resveratrol](RESVERATROL.md) | Digestive symptoms, adverse-event totals, safety denominators and the combination study need reconciliation. |

## Replay from the medicine directory

[Inputs](arms.csv) · [Totals per pair](comparison.csv) · [All passing terms](adjusted.csv) · [Individual trials](RESULTS.md) · [Additional source hashes](sources.csv) · [File checks](SHA256SUMS)

The first two commands require only the Python standard library. Use Python 3.11 or later. The last command also needs NumPy, SciPy and statsmodels.

```sh
python3 -S verify_tolerability.py
python3 -S -m unittest -q test_tolerability
python3 independent_adverse.py
```

To repeat the source checks in a new directory, use the [review environment](../../METHODS.md) with `requests` and those scientific libraries. Keep downloads outside the repository. Changes in a dated source can prevent exact replay. Use the aggregate replay above if that happens.

```sh
work=$(mktemp -d)
python3 safety_sources.py --cache "$work"
python3 -S verify_tolerability.py --cache "$work"
python3 independent_adverse.py --cache "$work/trials"
```

The [retrieval script](../../safety_sources.py) checks 68 trial IDs and a separate combination study. The [replay](../../verify_tolerability.py) regenerates and compares 18 files, including the [chart and results](../../safety_display.py). With the source cache it also checks the three US images and a supplement by hash, plus text and table checks in four articles. Images were read manually. The [second implementation](../../independent_adverse.py) checked the group assignments against the registry, every numeric row and all adjusted decisions. The maximum absolute disagreement was below 0.0000000001 percentage points for the intervals and below 0.000000000001 for the probabilities. Agreement between programs cannot establish the accuracy of the original reports.
