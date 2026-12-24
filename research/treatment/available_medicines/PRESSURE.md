# Can ordinary blood-pressure treatment help prevent dementia?

**Prioritize reliable pressure control in people who already need it as a prevention research question.** The strongest signal here comes from a multicomponent program for uncontrolled hypertension. These results do not establish an Alzheimer’s indication for candesartan or any other single product.

[Alzheimer’s decisions](AD.md) · [Raw group inputs](crhcp.tsv) · [Recompute](pressure.py) · [Source fingerprints](crhcp_inputs.csv)

## Which denominator belongs in the calculation?

The [China Rural Hypertension Control Project](https://www.nature.com/articles/s41591-025-03616-8) assigned 326 villages, 163 per group. The program included local providers, clinical supervision and stepwise medication adjustment. The target was under 130/80 mm Hg in this trial. Usual care had no assigned target. At four years the reported net reduction in systolic pressure was 22.0 mm Hg. The change of the rounded arm means in [Figure 2](https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-025-03616-8/MediaObjects/41591_2025_3616_MOESM3_ESM.xlsx) was 21.7 mm Hg. These are distinct estimates.

The original design focused first on pressure and then cardiovascular events. The investigators [added dementia for the 48-month extension](https://jamanetwork.com/journals/jamacardiology/fullarticle/2820165) before the end of the 36-month phase. The [registration](https://clinicaltrials.gov/study/NCT03527719) identifies all-cause dementia as the phase-three primary endpoint. Adjudicators were masked. Without comparable baseline dementia assessments we cannot be sure every case was new.

| At four years | Program | Usual care | Where to check |
|---|---:|---:|---|
| Enrolled | 17,407 | 16,588 | [Reporting summary](https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-025-03616-8/MediaObjects/41591_2025_3616_MOESM2_ESM.pdf) pp 2–3 and Figure 2 source, Sheet1 C10–C11 |
| General clinical follow-up | 15,972 | 15,072 | Reporting summary, also used in supplementary Table 7 |
| Known deaths | 1,269 | 1,392 | [Supplementary Table 2](https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-025-03616-8/MediaObjects/41591_2025_3616_MOESM1_ESM.pdf) |
| With cognitive assessment | 14,541 | 13,594 | Supplementary Table 5 and Figure 3 source, Sheet1 E3 and G3 |
| Dementia identified | 668 | 734 | [Figure 3 source data](https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-025-03616-8/MediaObjects/41591_2025_3616_MOESM4_ESM.xlsx), Sheet1 E3 and G3 |
| Dementia among those assessed | 4.59% | 5.40% | 668/14,541 vs 734/13,594 |
| Confirmed alive without dementia, if the deceased were excluded from assessment | 13,873 | 12,860 | Assessed minus cases |

The source data give **0.81 fewer per 100 assessed**. Supplementary Table 7 divides those same cases by everyone with clinical follow-up, giving 0.69 fewer per 100. A clinical contact does not establish that a person completed cognitive testing. We used the [specific denominators](https://academic.oup.com/eurheartj/article/46/46/5098/8258643) for cognition. The source sheets also list rates per follow-up time. A percentage at assessment and a rate are different measurements.

The primary cluster-aware risk ratio is 0.85 (95% interval 0.76–0.95). Additional covariate adjustment gives 0.88 (0.79–0.98), Figure 3 source J3 and L3. Keeping villages intact matters. We cannot reproduce those intervals from two marginal counts and do not give an independent-person interval for them.

## Could imbalance between groups explain the whole result?

We checked all two-way splits in Figure 3 that add back to the complete dementia totals as well as three partitions from supplementary Table 6. For each, we gave both arms the same mix of people using the pooled proportion in each stratum. For example, in the three age bands, compute each arm’s within-band fraction with dementia, multiply it by that band's share of all 28,135 assessed participants, and sum. [Every calculation](tables/crhcp_adjustment.csv) is checked against the overall numerators and denominators.

| Shared distribution | Difference per 100 assessed, program minus usual care |
|---|---:|
| As observed | −0.81 |
| Age split at 69 | −0.75 |
| Age under 65, 65–74, 75 or older | −0.65 |
| Sex | −0.80 |
| Initial systolic pressure split at 157.2 mm Hg | −0.89 |
| Use of pressure medicines at entry | −0.74 |
| Previous stroke | −0.76 |

None of these adjustments on its own erased the difference. The rows reuse the same people. They do not measure joint adjustment or between-village differences. The three-band age, background treatment and stroke groups were post hoc. The absolute difference for those assessed stays below the [one-per-100 research threshold](PLAN.md). The mean Functional Activities Questionnaire score at follow-up was 2.4 vs 2.6 out of 30, with lower better and median zero in both groups (supplementary Table 5). This does not show recovery of lost abilities.

## What if people who were missing did worse?

Our sensitivity check asks a different question. **What fraction of everyone enrolled was alive without dementia at four years?** Assume that the known deaths and cognitive assessments do not overlap. This leaves 1,597 and 1,602 with unknown joint status. Some could have died. We do not assert how they fared. We apply explicit hypothetical fractions to this remainder only, keeping known deaths as adverse outcomes.

| Assumed alive without dementia among unknowns | Program per 100 enrolled | Usual per 100 enrolled | Difference |
|---|---:|---:|---:|
| None in either group | 79.70 | 77.53 | +2.17 |
| Half in each group | 84.29 | 82.35 | +1.93 |
| All in both groups | 88.87 | 87.18 | +1.69 |
| Only the usual-care group | 79.70 | 87.18 | −7.49 |
| Only the program group | 88.87 | 77.53 | +11.35 |

The [full calculation](tables/crhcp_missing.csv) is linear in the unknown proportions. Giving both arms the same chance of a good outcome keeps the direction. Unequal follow-up can reverse it. These scenarios are neither confidence limits nor observed trial outcomes. They combine survival and cognition. A difference in mortality alone can move them.

The investigators used multiple imputation. Supplementary Tables 3 and 4 give adjusted risk ratios for dementia of 0.88 (0.81–0.95) and 0.89 (0.80–0.98). Both favor the intervention under their assumptions. We use the intervals. Some printed P values in those tables are hard to reconcile with the intervals under a conventional two-sided log-risk test. We lack the village records, exact tests and missingness patterns to resolve that.

## Does the result single out one drug?

No. At 48 months among participants reporting recent antihypertensive medication use, 7,113/14,198 in the program and 685/10,827 in usual care reported ACE inhibitors, 12,320 vs 5,766 calcium channel blockers and 9,086 vs 1,224 diuretics. Multiple drugs were common (supplementary Table 1). People were randomized by village to a program. No participant was assigned by that randomization to one of these drug classes against the others.

The [seven-year conference update](https://www.escardio.org/news/press/press-releases/long-term-intensive-blood-pressure-control-reduces-dementia-risk/) reports 8.85% vs 10.55%, or 1.70 fewer cases per 100, with adjusted risk ratio 0.85 (0.78–0.91). The update also reports 47.15% vs 49.78% with a serious adverse event. It adds three observational years to the same trial. We could verify these reported percentages but could not reconstruct the seven-year endpoint population from the four-year sheets.

**What could change the decision?** A trial of two indicated, comparably tolerated regimens achieving similar pressure, with baseline and follow-up cognition and function, would be more informative for choosing an inexpensive pill. Keep falls, kidney injury, symptomatic low pressure and death visible. The [independent SPRINT comparison](AD.md) gives a reason for that caution.
