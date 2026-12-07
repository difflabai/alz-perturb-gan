# Does epileptiform activity identify a cognitive response to levetiracetam?

**The four-week LEV-AD crossover trial supports testing low-dose levetiracetam again in Alzheimer’s disease with recorded epileptiform activity. It leaves memory preservation and everyday independence unproven.** Six of nine assessed people in that subgroup scored better on an interference-naming task during levetiracetam than placebo. Four of 13 improved without recorded activity. The primary executive-function outcome and daily activities showed little difference in the overall trial. The larger 78-week HOPE4MCI trial recorded similar proportions worsening by at least one clinical point on drug and placebo. Neither trial establishes a cognitive indication or a rule for selecting patients in practice. [LEV-AD trial](https://doi.org/10.1001/jamaneurol.2021.3310) · [HOPE4MCI trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC10865488/)

## The short-term crossover signal

LEV-AD randomized 34 adults with relatively early Alzheimer’s disease, mean age 62, to two treatment sequences. Each person received levetiracetam 125 mg twice daily for four weeks and placebo for four weeks, with four weeks of washout. The mean measured serum drug concentration was 3.8 µg/mL (SD 1.7). Thirteen participants had recorded epileptiform activity based on prior history or extended testing that included overnight video EEG and one-hour MEG-EEG. Twenty-eight participants completed the trial. We recovered all 22 pairs of period-specific Stroop changes from the connecting lines in Figure 2A. A positive contrast means the person did better on the task during drug treatment. The figure does not supply a sequence, site or day-to-day functional response for each pair. [LEV-AD methods and Figure 2](https://jamanetwork.com/journals/jamaneurology/fullarticle/2784539) · [All paired observations](paired.csv)

| Stroop response, drug minus placebo | Recorded epileptiform activity | No recorded activity |
| --- | ---: | ---: |
| Randomized / with paired task scores | 13 / 9 | 21 / 13 |
| Better / unchanged / worse | 6 / 0 / 3 | 4 / 1 / 8 |
| Mean difference, points | +7.44 | −0.31 |
| Median difference, points | +7 | −2 |

The subgroup difference was 7.75 points. Omitting any one measured patient left a difference between 5.68 and 9.18. The pooled-variance test gave p=0.039, reproducing the paper’s p=0.04. A Welch analysis allowing unequal variances gave a 95% interval of −0.21 to 15.71 (p=0.055). Permuting the subgroup labels gave p=0.040 under exchangeability. The subgroup contrast was exploratory, multiple tests were investigated, and recording epileptiform activity was observational. If each missing paired score could have gone either way, the difference in the proportion with any gain across everyone randomized ranges from 11 percentage points lower to 58 higher in the recorded-activity group. A small positive task change has no established everyday meaning in this study. [Analysis and uncertainty](results.json)

Across all participants assessed for each outcome, the estimated treatment effect was +0.07 on the primary NIH-EXAMINER composite (95% CI −0.18 to 0.32), −1.0 on ADAS-Cog (−3.4 to 1.5), and +0.1 on ADCS daily activities (−1.1 to 1.3). A spatial navigation analysis suggesting benefit used five people with epileptiform activity. The UCSF site showed a Stroop gain, and the study reported differences between sites. The plotted pairs do not permit a joint adjustment for site and treatment period. Mild adverse effects were reported by 7/33 during drug and 6/32 during placebo. No participant stopped because of an adverse event. Seizure treatment is a separate clinical decision. [Registered outcomes](https://clinicaltrials.gov/study/NCT02002819?tab=results) · [Site, safety and spatial results](https://doi.org/10.1001/jamaneurol.2021.3310)

## Can a model improve the forecast for a new participant?

We assigned whole paired observations to four folds within the two groups. All 16 ParticleGAN 0.16.2 fits used the ALZ Unified v17 formulation. Each forecast used only the group and the other participants’ paired responses. The reported subgroup means were known before this reanalysis. Each patient appears once in the scoring. The shrinkage baseline adds four observations at the training-wide mean or improvement rate to the subgroup estimate. [Frozen design](protocol.md) · [Individual held-out forecasts](forecasts.json)

| Forecast | Mean absolute error in Stroop points | Brier score for any gain |
| --- | ---: | ---: |
| Training-wide mean or rate | 7.67 | 0.265 |
| Subgroup mean or rate | 6.55 | 0.257 |
| Subgroup estimate with shrinkage | 6.78 | 0.252 |
| ParticleGAN primary | 7.17 | 0.268 |
| ParticleGAN challenger | 7.17 | 0.264 |

The subgroup mean gave the smallest point error and shrinkage gave the best probability forecasts. ParticleGAN failed its advancement rule. An independent replication would need extended recordings before randomization, both prespecified groups, masked scoring and an outcome that matters in daily life. For planning only, keeping the observed subgroup prevalence, score availability and within-group variability gives about 62 randomized participants for 80% power to detect the observed interaction, or 245 for half that interaction (two-sided 5% level, normal approximation). These estimates omit multiplicity, uncertainty in the pilot signal and sample needs for a functional outcome. [Fits and calculations](results.json)

## Does the signal extend to slowing clinical decline?

HOPE4MCI randomized 164 amyloid-positive people with amnestic MCI to extended-release levetiracetam (AGB101, 220 mg once daily) or placebo for 78 weeks. It did not use the LEV-AD epileptiform classifier. The prespecified analysis adjusting for missing follow-up estimated 1.12 points of worsening on the Clinical Dementia Rating Sum of Boxes (CDR-SB) on drug and 1.22 on placebo, a difference of −0.10 (95% CI −0.85 to 0.58). Higher scores indicate worse cognition and function. The observed mean change in daily function on the Functional Activities Questionnaire was 4.0 on drug versus 3.6 on placebo, a 0.40-point difference (unadjusted 95% CI −1.73 to 2.53, +0.07 pooled SD). The observed MMSE difference was −0.30 points (−1.47 to 0.87, −0.09 pooled SD). These endpoints had different numbers of missing assessments. [HOPE4MCI](https://pmc.ncbi.nlm.nih.gov/articles/PMC10865488/) · [Posted trial results](https://clinicaltrials.gov/study/NCT03486938?tab=results)

We counted all 124 measured CDR-SB changes from supplementary Figure S2. The overall plot includes two participants of unknown genotype, one per arm. The extracted distributions reproduce the participant counts, means and SDs in Table 2 for all six plotted groups. We examined several worsening thresholds after locating the individual data. One point is close to the average change associated with clinician-rated meaningful decline in an independent MCI cohort. [Score distributions and secondary outcomes](hope_scores.json) · [Study of clinically meaningful change](https://doi.org/10.1016/j.trci.2019.06.005)

| Population at 78 weeks | At least 1 point worse, drug / placebo | At least 2 points worse, drug / placebo | Missing CDR-SB, drug / placebo |
| --- | --- | --- | --- |
| All randomized | 25/56 vs 30/68 | 10/56 vs 18/68 | 25/81 vs 15/83 |
| APOE ε4 noncarriers | 7/17 vs 11/27 | 3/17 vs 8/27 | 9/26 vs 10/37 |
| APOE ε4 carriers | 17/38 vs 18/40 | 6/38 vs 10/40 | 16/54 vs 5/45 |

Overall the one-point difference among assessed patients was +0.5 percentage points (95% CI −16.5 to 17.6) and the two-point difference was −8.6 (−22.6 to 6.4), drug minus placebo. For the one-point outcome, counting unknown results in both directions gives randomized bounds of −23.4 to +25.6 points. The observed mean favored drug by 0.19 CDR-SB points. If missing placebo outcomes resembled measured placebo outcomes, an additional 0.60 points of worsening in missing drug recipients relative to measured drug recipients would erase that raw mean advantage. The prespecified adjusted estimate above already incorporates earlier assessments and covariates. [Threshold and missingness calculations](results.json)

The reported 40% reduction in mean progression among APOE ε4 noncarriers compares 0.68 with 1.13 CDR-SB points in the observed subgroup. The observed treatment difference was −0.45 in noncarriers and −0.10 in carriers. Their interaction was −0.35 (approximate Welch 95% CI −1.65 to 0.94). The one-point worsening fractions were almost identical within each genotype stratum. An exploratory analysis of 44 noncarriers who completed follow-up reported less left entorhinal volume loss on drug. It reused the same trial and did not establish a cognitive responder group. Among exposed participants, adverse events judged treatment-related occurred in 9/78 on drug and 3/83 on placebo. Six versus three stopped drug for adverse events. Two deaths were reported on drug and none on placebo. Investigators classified no serious event as treatment-related. [Primary study and safety Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC10865488/) · [Imaging follow-up](https://pmc.ncbi.nlm.nih.gov/articles/PMC11694516/)

In ILiAD, eight people completed the crossover at a higher dose (500 mg twice daily at maintenance). None had epileptiform activity on baseline EEG. Pandemic interruptions left only two people per starting arm with usable repeated memory-task data. This trial cannot independently validate the positive subgroup. Another completed crossover study registered cognitive testing and baseline hyperexcitability analyses, with no randomized treatment results posted in its registry record on 7 December 2026. A proposed AGB101 trial using entorhinal volume as its primary outcome was withdrawn before enrollment. Independent clinical replication remains the decision-changing evidence. [ILiAD](https://pmc.ncbi.nlm.nih.gov/articles/PMC11633694/) · [Completed trial and analysis plan](https://clinicaltrials.gov/study/NCT03875638) · [Withdrawn AGB101 trial](https://clinicaltrials.gov/study/NCT05986721)

## Reproduce

Use the [ALZ training environment](../replication_priorities/risk_readout/requirements.txt) with SciPy and Pillow. Run from this directory. For figure extraction, save the publisher’s full-resolution 1923 × 690 Figure 2 PNG. The extractor checks its SHA-256, axis positions, marker centers, and line recovery at two darkness thresholds. The paired scores are included for replay. The HOPE4MCI extractor fetches the original article and supplement, reads the three embedded panel bitmaps, and verifies every arm against the published moments. Each model refit checks the current PyPI wheel and compares weights and all draws with the archive. [LEV-AD Figure 2](https://jamanetwork.com/journals/jamaneurology/fullarticle/2784539#noi210060f2)

```sh
python figure.py /path/to/Figure2.png
for fold in 0 1 2 3; do
  for variant in primary challenger; do
    for seed in 22 251; do python fit.py "$fold" "$variant" "$seed"; done
  done
done
python forecast.py
python hope.py
python registry.py
python evaluate.py
python verify.py
```
