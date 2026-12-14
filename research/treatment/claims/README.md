# What the human claims study can tell us about Alzheimer’s drug rankings

**Request clarification before using the 12-drug list as a benchmark.** Our existing tau and ATP networks recovered none of the eight previously masked entries in ten choices. The earlier biological assays also gave little support for the listed drugs. These findings do not settle whether any drug prevents dementia. No candidate earns a clinical recommendation from this comparison.

[Draft to the investigators](clarification.md) · [Study](https://www.nature.com/articles/s41593-026-02472-0) · [Figure 6 source data](https://static-content.springer.com/esm/art%3A10.1038%2Fs41593-026-02472-0/MediaObjects/41593_2026_2472_MOESM9_ESM.zip) · [Supplementary tables](https://static-content.springer.com/esm/art%3A10.1038%2Fs41593-026-02472-0/MediaObjects/41593_2026_2472_MOESM3_ESM.xlsx)

## Which 12 drugs?

The paper describes 12 drugs associated with a lower rate of Alzheimer’s diagnosis across four exposure definitions at a false discovery rate below 0.05. All four analyses used the same 111,680 people with mild cognitive impairment. Figure 6b’s four indicators plus its genetic indicator recover all 12 plotted drugs. The column named `FDR_MCI` in Figure 6c falls below 0.05 in 33/48 rows. Only amlodipine, apixaban, gabapentin and levetiracetam meet that literal threshold four times. Trazodone meets it three times. Baclofen meets it once. The label `MR_sig` identifies the type of genetic evidence and is separate. [Twelve rows by model](threshold.csv) · [Indicator overlaps](overlap.csv)

**A difference in the adjustment method could explain this.** We checked what could be reconstructed after seeing the table. Assuming conventional two-sided 95% log-Wald confidence intervals and rounding to the nearest 0.01, all 48 values are compatible with multiplying an unadjusted P value by 210 and capping at one. In 27 rows the value is too large for standard Benjamini–Hochberg correction across exactly 210 drug tests per exposure definition under these assumptions. This check cannot identify the actual correction. The study may have used another test family, an alternative interval calculation or different columns in different analyses. The public [example regressions](https://github.com/ChengF-Lab/alzMRTargets/blob/main/5_DWAS_sample_codes.r) and [plot script](https://github.com/ChengF-Lab/alzMRTargets/blob/main/4_plot/DWAS_Fig5c.R) do not supply the complete vector of P values used in this analysis.

For each row, we allow every log hazard and standard error consistent with the three rounded values. The minimum and maximum test statistics occur at the vertices of this region. For a conservative upper bound on the [Benjamini–Hochberg value](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html), count the other displayed tests in the same model whose maximum raw P is below this row’s minimum. That count plus one is a lower bound on rank. Multiply the row’s maximum P by 210 and divide by this rank, capping at one. Additional smaller P values among the unreported tests only lower the bound. [Interval calculations](adjustment_check.csv)

## Which trazodone comparison?

The [methods](https://static-content.springer.com/esm/art%3A10.1038%2Fs41593-026-02472-0/MediaObjects/41593_2026_2472_MOESM1_ESM.pdf) describe prescription coverage during follow-up in the main cohort. Classification using future prescriptions can depend on how long someone remains under observation. A separate MarketScan analysis compared trazodone with escitalopram and reported an adjusted hazard ratio of 0.78.

Supplementary Table 14 has **59,920** people across trazodone (8,128) and the broad ATC-N06 comparison (51,792). For 664 summarized baseline measures, 49 absolute standardized differences exceed 0.10. Sleep-wake diagnoses differ most, 52.6% versus 37.0%. These are the broader groups. We could not verify balance after weighting for the exact escitalopram comparison. [Summary](covariates.csv) · [Largest differences](imbalances.csv)

The plotted **15,043** starting at risk differ from those denominators. We read the step functions at each available horizon.

| Day | Trazodone cumulative diagnoses | Escitalopram cumulative diagnoses | Difference in percentage points | At risk, respectively |
| ---: | ---: | ---: | ---: | ---: |
| 365 | 6.94% | 9.32% | −2.37 | 5,093 / 4,386 |
| 730 | 10.89% | 14.86% | −3.96 | 3,206 / 2,585 |
| 1,092, last available | 13.35% | 19.83% | −6.49 | 1,997 / 1,543 |

The [post hoc check](CHECK.md) reproduced every plotted survival estimate and both [Greenwood log-log limits](https://lifelines.readthedocs.io/en/stable/fitters/univariate/KaplanMeierFitter.html) within 0.000000001. All 999 decreasing steps imply whole event counts to within 0.000007 using the corresponding risk set. The conventional arithmetic gives 749 and 930 events. A two-group Cox score using these risk sets and Breslow ties gives 0.6963. We bounded the contribution of 16 days with an event in one group and a missing risk set in the other. This descriptive calculation cannot reproduce a covariate-adjusted effect. It cannot establish which weights the authors used. Pointwise limits on each curve do not give an interval on their difference. [Landmarks](landmarks.csv) · [Numerical checks](curve_check.csv) · [Grouped comparison](aggregate_cox.csv)

## Can the model find this shortlist?

The [plan](PROTOCOL.md) and [rankings](https://github.com/difflabai/alz-perturb-gan/commit/7fb4dc485ebaff69dd968cfae1d6864276b1238e) preceded opening the outcome columns. The figure contains a selected 117 of 210 drug names. We retained 105 after excluding six unsuitable labels, two ambiguous matches and four labels forming two shared connectivity pairs. Set aside four names known in advance. The frozen three-network model, five-neighbor mean, closest training hit and ridge each recovered **0/10** from the other 101. Random selection would average 0.79. Network average precision was 0.075 versus 0.083 for the five-neighbor rule, difference −0.009 (95% paired chemical-group interval −0.049 to +0.023). Among 25 previously unseen connectivities the network recovered one of two in ten slots, matching the neighbor mean. On 71 exact assay matches the family-held-out model recovered one of five in ten slots. These tests measure membership in the authors’ plotted list. Other plotted names have no assigned clinical failure status here. [Registry](registry.csv) · [Performance](performance.csv) · [Selections](tested.csv)

Among the twelve, **0/8** with exact tau matches passed the tau and ATP rule and **0/7** with eligible amyloid matches passed the amyloid and survival rule. None had a match in the separate neurite injury table. Missing outcomes cannot establish safety. Drug targets in [the overlap table](evidence.csv) are the authors' labels. For example, their ACE link for losartan should not be interpreted as direct inhibition. [The label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=9949448f-c3b9-44ee-94ed-c1aca8c90f39) describes AT1 receptor blockade and explicitly excludes ACE inhibition by losartan or its active metabolite.

## What matters to a treatment decision

A [small randomized trial](https://pubmed.ncbi.nlm.nih.gov/24495406/) found improved sleep with trazodone in people with Alzheimer’s disease and sleep disturbance, without detectable improvement in cognition or daily activities. [A separate cohort comparison](https://pubmed.ncbi.nlm.nih.gov/34564898/) gave no consistent evidence for slower cognitive decline. [The prescribing information](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=9426f88d-2f3f-4dc9-ba17-f4bc0be91963) warns about orthostatic hypotension, syncope and impairment of cognition or movement. For levetiracetam, [HOPE4MCI](https://pubmed.ncbi.nlm.nih.gov/38356475/) found an 18-month between-group CDR-SB difference of −0.10 (95% CI −0.85 to +0.58) with its tested formulation. The four-drug threshold check supplies no reason to prioritize a prescription. The useful next evidence would be an independently balanced comparison with common time zero, documented indication and actual memory, function and harm outcomes.

## Replay with the two public files linked above

```sh
cd research/treatment/claims
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B freeze.py "$DATA"
python -B claims.py "$DATA"
python -B curves.py "$DATA"
python -B correction.py "$DATA"
python -B -m unittest test_audit
```

Use the [research dependencies](../requirements.txt) with the original filenames in one directory. These commands use the committed identities and check all tables. No individual-level claims data are needed.
