# Does a late functional signal justify oral semaglutide for early Alzheimer’s disease?

**The two trials give no reproducible reason to use oral semaglutide to slow symptomatic Alzheimer’s disease.** In 3,808 adults with amyloid-confirmed mild cognitive impairment or mild dementia, two years of treatment produced essentially the same decline on the Clinical Dementia Rating–Sum of Boxes (CDR-SB) as placebo. The drug-minus-placebo differences were −0.08 points (95% CI −0.35 to +0.20) in EVOKE and +0.10 (−0.17 to +0.38) in EVOKE+. The corresponding daily-function differences on the 53-point ADCS-ADL-MCI were −0.25 (−1.22 to +0.72) and −0.03 (−0.97 to +0.91). Participants could reduce their daily dose from 14 mg. [Randomized trials and endpoints](https://pubmed.ncbi.nlm.nih.gov/41865758/)

## What happened at week 130?

A published reanalysis reported a week-130 functional advantage in **EVOKE** with p = 0.0039. The author identified the investigators’ CTAD presentation as the source. Slide 23 shows mean changes among 460 semaglutide and 492 placebo participants in EVOKE. Reading its vector error bars yields −8.40 versus −8.29 points, a difference of **−0.11** (95% CI −1.55 to +1.33, p = 0.88). The direction favors placebo. The EVOKE+ slide yields **+1.25** (−0.07 to +2.57, p = 0.064). Neither reproduces the reported finding. These unadjusted intervals compare independent arms at one visit. A positive difference favors preserved function. [Reanalysis](https://doi.org/10.1177/13872877261458402) · [Cited trial presentation, slide 23](https://sciencehub.novonordisk.com/content/dam/sciencehub/global/en/congresses-and-scientific-publications/congresses/ctad2025/johannsen1/sliders/Symposium_4_Cummings_Jeffrey_V2_OH.pdf) · [Recovered arm means, standard errors and counts](function.json)

The peer-reviewed article’s Figure 3 uses the smaller **on-treatment** sample. It also shows opposite directions across trials at week 130. EVOKE+ has a nominal positive result. Adjustment over just the two late visits in the two trials gives p = 0.066 for that comparison at the central pixel readings. Moving each whisker cap by up to two pixels leaves the EVOKE contrast between −0.56 and −0.41 and the EVOKE+ contrast between +1.53 and +1.68. The direction discrepancy persists even though the nominal p-values depend on graph precision. [Publisher Figure 3](https://ars.els-cdn.com/content/image/1-s2.0-S0140673626004599-gr3_lrg.jpg) · [Per-visit tests, multiplicity and digitization sensitivity](results.json)

| Evidence at week 130 | EVOKE difference (95% CI) | EVOKE+ difference (95% CI) |
| --- | ---: | ---: |
| Conference, observed participants | −0.11 (−1.55 to +1.33) | +1.25 (−0.07 to +2.57) |
| Journal, observed on treatment | −0.48 (−1.79 to +0.82) | +1.60 (+0.29 to +2.92) |

The conference presentation used a treatment-policy analysis at week 104, including follow-up after stopping trial medication. The journal figure’s two-year estimates assume continued treatment, allow additional Alzheimer’s medications and incorporate death as a composite outcome. The connected lines in both figures show observed visit means. Changing the analysis population changes both the contrasts and the number assessed. The presentation and journal describe the same participants. [Trial appendix, pp. 25–27](https://ars.els-cdn.com/content/image/1-s2.0-S0140673626004599-mmc1.pdf)

## What the final registry reports add

The September 2026 EU reports give numerical three-year summaries. Both point estimates favor semaglutide on daily function. Of the 3,808 randomized participants, 982 (25.8%) contributed a three-year daily-function score. Many participants could not reach the visit before the trials stopped. The forms explicitly describe the resulting analysis as incomplete. [EVOKE final results](https://euclinicaltrials.eu/ctis-public/view/2023-506919-18-00) · [EVOKE+ final results](https://euclinicaltrials.eu/ctis-public/view/2023-506918-45-00) · [Extracted registry results](registry.json)

| Week 156 | EVOKE semaglutide / placebo | EVOKE+ semaglutide / placebo | Combined difference (95% CI) |
| --- | ---: | ---: | ---: |
| Daily-function change, higher is better | −9.9 / −11.1 (256 / 262 people) | −8.8 / −9.7 (233 / 231) | +1.06 (−0.37 to +2.49) |
| CDR-SB change, lower is better | +3.4 / +3.5 (251 / 261) | +3.0 / +3.1 (226 / 223) | −0.10 (−0.53 to +0.33) |

The combined estimates use inverse-variance weights within each endpoint and concern participants with an available score. Holding unobserved placebo participants at their arm’s observed mean, the positive daily-function difference would reach zero if unobserved semaglutide participants averaged **1.66 points worse** than observed semaglutide participants in EVOKE, or **1.18 worse** in EVOKE+. These are hypothetical score shifts that show dependence on missing outcomes. They neither estimate the missing scores nor attribute absence to treatment. The source figures and final reports agree on the conference week-156 denominators in all four arms. [Sensitivity calculations](score.py) · [Independent checks](verify.py)

![Late differences in daily function, with numbers assessed on semaglutide and placebo](function.png)

## Could ParticleGAN forecast clinical worsening in the second trial?

Four fits learned the distribution of time to a worse global CDR stage from the two EVOKE curves alone. We froze their treatment contrasts, then added each to the local EVOKE+ placebo risk to predict the held-out semaglutide arm. Assessing halfway between the six-month visits avoids reading a curve during a steep assessment step. By week 143 about **52.5%** had progressed on semaglutide and **53.0%** on placebo in EVOKE+. The trial’s full follow-up hazard ratios for stage progression were 1.01 (95% CI 0.89–1.15) in EVOKE and 0.98 (0.86–1.12) in EVOKE+. The pooled comparison restricted to baseline CDR 0.5 and progression to at least 1 was 0.97 (0.87–1.08). [Appendix figures S2 and S7](https://ars.els-cdn.com/content/image/1-s2.0-S0140673626004599-mmc1.pdf) · [Frozen forecast](forecasts.json)

| Forecast of EVOKE+ treated risk | Week 143 forecast | Mean absolute error over five visits, percentage points |
| --- | ---: | ---: |
| Local EVOKE+ placebo | 53.0% | 0.50 |
| Local placebo plus empirical EVOKE difference | 52.0% | 1.19 |
| Local placebo plus primary ParticleGAN difference | 52.8% | 0.51 |
| Local placebo plus challenger ParticleGAN difference | 52.6% | 0.47 |
| Primary ParticleGAN transferred directly | 62.1% | 3.26 |

The primary model came closer at week 143 but missed the rule requiring improvement over both baselines across all five visits as well. The challenger’s mean advantage over local placebo was 0.03 percentage points. One pixel spans 0.24 percentage points, the EVOKE+ curves overlap at week 39, and allowing either target curve to move by three pixels permits either ranking. The week-156 risk sets had fallen to 70/67 in EVOKE and 83/69 in EVOKE+. The fits use a quantile grid to represent published risks. The results apply to trial arms and do not identify individuals who benefit. [Design and advancement rule](PROTOCOL.md) · [All scores and reading sensitivities](results.json)

## Treatment burden and the next decision

Pooled across safety participants, adverse events led to permanent discontinuation in **321/1,896 (16.9%)** with semaglutide and **159/1,902 (8.4%)** with placebo. Weight decrease was reported in 36.5% versus 7.4% and nausea in 24.3% versus 6.8%. Serious events occurred in 20.4% versus 23.8%, and fatal events affected 51 participants in each arm. Among semaglutide participants with week-104 dosing records, 456/763 in EVOKE and 477/817 in EVOKE+ were receiving 14 mg. These trials do not justify prioritising the same regimen for a further unselected Alzheimer’s efficacy trial. [Dose and adverse-event tables S1 and S4](https://ars.els-cdn.com/content/image/1-s2.0-S0140673626004599-mmc1.pdf)

For another GLP-1 drug, the open question is whether a cognitive signal carries through to daily function. In the independent 204-person ELAD trial, liraglutide had a nominal secondary advantage of 0.15 standardized units on the ADAS-Exec composite (95% CI 0.03 to 0.28). The primary brain-metabolism endpoint was negative. Differences were −0.58 points on ADCS-ADL (−3.13 to +1.97) and −0.06 on CDR-SB (−0.57 to +0.44). Replicated cognitive benefit accompanied by daily-function preservation and acceptable weight loss would change the decision. [ELAD randomized trial](https://www.nature.com/articles/s41591-025-04106-7)

## Reproduction

From this directory, use the [reference CPU environment](../replication_priorities/risk_readout/requirements.txt) for model fits. Each fit checks the installed ParticleGAN code and published wheel against the current PyPI release and the exact [ALZ Unified v17 settings](../replication_priorities/inputs/formulation.json). Parsing and evaluation require NumPy, SciPy, Pillow, requests, statsmodels, matplotlib, Poppler and Tesseract. The verified extraction used Poppler 26.01.0. PDF and figure digests bind the input versions. The EVOKE+ registry report is a scan. The extraction reads the individual table cells, and the counts were checked against the conference figure. [Source-only model states and draws](weights/)

```sh
python -B progression.py evoke
for variant in primary challenger; do
  for seed in 22 251; do
    python -B fit.py "$variant" "$seed" || exit 1
  done
done
python -B forecast.py
python -B progression.py plus
python -B function.py
python -B registry.py
python -B score.py
python -B verify.py
python -B figure.py
```
