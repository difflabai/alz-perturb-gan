# Does adding empagliflozin to intranasal insulin improve memory or daily function?

The four-week randomized trial gives a reason to keep an insulin-only arm in future studies. Among participants with cognitive results, insulin alone and the combination each gained **0.2 points** on the registered cognitive composite. On ADAS-Cog14 the combination averaged **2.5 points worse** than insulin alone (approximate 95% CI 1.29 points better to 6.29 worse). The uncertainty and missing outcomes leave both benefit and harm possible. Neither outcome supports prioritizing the combination for clinical use. [Registry results](https://clinicaltrials.gov/study/NCT05081219?tab=results) · [Factorial trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC12504051/)

## What the four groups tell us

The study randomized 47 people to nasal insulin, oral empagliflozin, both or double placebo. Among 42 with follow-up, 33 had mild cognitive impairment, five had dementia and four were cognitively normal with amyloid positivity. The study used the Aptar CPS device and assessed cognition as a secondary outcome. The reported arm means below are changes from baseline. The registered PACC5 description lists free/cued selective reminding, while the article's modified composite specifies delayed Rey Auditory Verbal Learning Test recall. The registry also rounds changes to one decimal. [Trial methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12504051/) · [Registered instruments, counts and results](https://clinicaltrials.gov/study/NCT05081219?tab=results)

| Four-week outcome | Placebo (n=8) | Insulin (n=9) | Empagliflozin (n=12) | Both (n=11) | Adding empagliflozin to insulin, approximate 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cognitive composite, higher is better | −0.1 | +0.2 | 0.0 | +0.2 | 0.00 (−0.15 to +0.15) |
| ADAS-Cog14, lower is better | +1.2 | −0.5 | +1.0 | +2.0 | +2.5 (−1.29 to +6.29) |

![Four-week cognitive contrasts with approximate 95% Welch intervals from registered means and standard deviations](cognitive_effects.png)

The paper's adjusted modified-composite changes were +0.11 for insulin, +0.08 for the combination and −0.18 for placebo. Both active arms compared favorably with placebo in exploratory comparisons. The directly relevant difference between their adjusted estimates is −0.03. The supplement gives each estimate's interval but omits the covariance needed for an adjusted head-to-head interval. Daily activity improved by 0.39 points in the pooled insulin arms and 2.56 in the arms without insulin. Only two treatment-related adverse events were counted in the combination arm. The registry recorded zero participants with a treatment-related **serious** event among 46 evaluated overall, including 0/11 taking both drugs. For the latter group the one-sided exact 95% upper limit is 23.8% over four weeks. [Trial tables 3–4](https://pmc.ncbi.nlm.nih.gov/articles/PMC12504051/) · [Supplementary table 3](https://pmc-oa-opendata.s3.amazonaws.com/PMC12504051.1/ALZ-21-e70704-s004.pdf) · [Safety results](https://clinicaltrials.gov/study/NCT05081219?tab=results)

Five of 14 people assigned insulin alone lacked registry cognitive summaries, compared with zero of 11 assigned both drugs. If the five missing insulin recipients averaged −0.08 on the composite, the combination advantage across all assigned participants would reach +0.10. If they averaged +0.48 it would favor insulin alone by 0.10 instead. The ADAS-Cog14 difference would reach zero if those five averaged 6.5 points of worsening. These are sensitivity thresholds derived from rounded means. The missing participants' outcomes are unknown. [Flow and denominators](https://clinicaltrials.gov/study/NCT05081219?tab=results) · [Calculations](interpretation.json)

## Did the forecast improve the decision?

We trained ParticleGAN 0.16.2 using the identical ALZ Unified v17 primary and challenger settings. TEAM-AD contributed five continuous outcomes at eight visits in one randomized vitamin E–memantine study. Each training row is an aggregate treatment interaction. After centering and scaling on the source, we modeled the departure from additive effects according to whether both monotherapies had favorable estimates. Twenty-four of 40 source rows met that condition, as did both target measures. The protocol discloses prior knowledge of the published marginal results. Four completed fits and all forecasts were committed before opening the combination arm's registry values. [Development trial](https://clinicaltrials.gov/study/NCT00235716?tab=results) · [Protocol](PROTOCOL.md) · [Frozen forecasts](forecasts.json)

The primary forecast +0.319 on the cognitive composite and −0.79 on ADAS-Cog14 for the combination. Retaining the stronger single-agent result forecast +0.20 and −0.50. Averaged over the two endpoints, absolute error in placebo-SD units was **0.452 for ParticleGAN**, 0.418 for additivity, 0.291 for ridge and **0.272 for the stronger single agent**. The primary model missed the direction of the added effect on both rounded endpoints. It also scored worse than the stronger single agent over the entire one-decimal rounding range of the reserved combination means and placebo scoring SDs with predictions frozen. The comparison spans one external trial and two outcomes in the same people. It does not establish a general ranking of combination treatments. [All errors and source sensitivities](results.json)

The model already missed an observable difference within TEAM-AD. When both monotherapies looked favorable, the observed combination fell short of additivity by 0.450 normalized units on average. The primary generated mean was +0.047. For the other source rows the corresponding means were +0.544 observed and +0.069 generated. The fitted model distinguished the two conditions by only 0.021 units, compared with 0.994 in the source. This checks the conditional fit before drawing conclusions about how the drugs differ between studies. [Source and generated conditional means at all three checkpoints](interpretation.json)

## Delivery and longer-term outcomes

A PET study with the same CPS device detected radiolabeled insulin in the brain in seven cognitively normal older adults and nine adults with mild cognitive impairment. A separate randomized dose-order study shows how little is known about the relationship between dose and CSF insulin. Of eight assigned to CPS, one completed the 20-then-40 sequence and four completed the reverse. Comparing 40 with 20 IU, the mean CSF insulin change differed by +0.22 and −0.08 micro-units/mL respectively. Weighting completers gives −0.02, weighting the two sequences equally gives +0.07. Word recall changes similarly switch from −0.4 to +0.5 words. Equal weighting gives one person half the weight. Differential completion, possible period effects and missing paired measurements limit dose selection. [Human PET study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12284729/) · [Randomized crossover results](https://clinicaltrials.gov/study/NCT04199767?tab=results)

In the larger SNIFF study, 240 participants were randomized in the primary device cohort. At one year the insulin–placebo difference on ADAS-Cog12 was +0.026 points (95% CI −1.77 to +1.82), and mean daily-function change was −3.63 versus −4.26. An earlier 49-person cohort using another device had an ADAS-Cog12 difference of −2.81 (−6.09 to +0.45). The difference between randomized treatment contrasts across those sequential cohorts was approximately −2.84 (−6.57 to +0.90). Devices were used in different cohorts and the dose schedule differed from the four-week trial. The evidence supports central delivery with CPS and leaves sustained cognitive or functional benefit unestablished. [SNIFF trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC7309571/) · [Twelve-month outcomes](https://clinicaltrials.gov/study/NCT01767909?tab=results)

As checked on December 7, 2026, REVITAA-ALZ registered a six-month comparison of insulin, empagliflozin and double placebo added to anti-amyloid therapy in 30 planned participants. The design has no joint-treatment arm. A separate 12-month trial, COMMETS, tests insulin with **oral semaglutide** in people with MCI and metabolic syndrome. It had no posted results. We froze the conditional combination forecast and its comparators for its primary cognitive composite. Its forecast becomes numerically evaluable once the three non-combination arm means and placebo SE are available. [New add-on study](https://clinicaltrials.gov/study/NCT07756294) · [COMMETS](https://clinicaltrials.gov/study/NCT06072963) · [Prospective rule](prospective.json)

## Reproduction

Use the [shared ALZ environment](../replication_priorities/risk_readout/requirements.txt) with SciPy, Matplotlib and Poppler. Run these commands from the repository root.

```bash
for part in development available reserved; do python -B research/nasal_insulin/source.py "$part"; done
for variant in primary challenger; do
  for seed in 22 251; do python -B research/nasal_insulin/forecast.py train "$variant" "$seed"; done
done
python -B research/nasal_insulin/forecast.py freeze
python -B research/nasal_insulin/score.py
python -B research/nasal_insulin/interpret.py
python -B research/nasal_insulin/prospective.py
python -B research/nasal_insulin/verify.py
python -B research/nasal_insulin/figure.py
python -B research/build.py --check
```
