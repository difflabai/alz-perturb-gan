# Early CPAP support when sleep apnea accompanies cognitive impairment

**Offering help with CPAP use is supported by randomized evidence. Using ParticleGAN to ration that help to people with MCI or Alzheimer’s disease remains unvalidated.** In the independent UK sleep-clinic sample, 118/200 people had low use by three months. The primary model forecast 68.7% assuming the original study’s pattern frequencies. Simply carrying forward the original cohort’s day-14 proportion gave 58.8%. In two MCI cohorts, 17/55 and 46/174 fell below a different four-hour criterion. Older adults with symptomatic obstructive sleep apnea can experience less daytime sleepiness on CPAP. Whether it preserves memory or everyday independence in Alzheimer’s remains uncertain. [UK study and supplement](https://pmc.ncbi.nlm.nih.gov/articles/PMC12015089/) · [MCI clinic cohort](https://pubmed.ncbi.nlm.nih.gov/38225442/) · [Amnestic MCI cohort](https://pmc.ncbi.nlm.nih.gov/articles/PMC11007392/) · [Randomized older-adult outcomes](https://pubmed.ncbi.nlm.nih.gov/25172769/)

![Published and modeled risks by usage pattern, alongside bounds on the sensitivity and positive predictive value of early low CPAP use](early_use.png)

## What an early device download identifies

The derivation sample comprised 1,000 people starting CPAP in five UK centers in 2019 and 2020. The study tracked use from night one and applied a four-hour nightly criterion with a 70%-of-nights requirement. Its three-month endpoint includes the first two weeks. A person with low use early may still use CPAP regularly later. A cleaner test of persistence would use days 15–90 as the outcome. The investigators’ six derivation classes used data through day 90, including the outcome. The class estimates came from repeated posterior class assignments. Consequently, exact patient counts by class are unavailable. [Derivation tables 1–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC12015089/) · [Source probabilities](development.csv)

For a service using the actual device download, the original class tables bound how well a flag for early low use could identify later underuse. We let every early/late joint distribution consistent with the reported marginals be feasible, and allowed each published prevalence and rate to vary within its rounding interval. Numbers below describe the entire derivation cohort. They are identification bounds, with sampling uncertainty additional.

| Flag timing | Fraction offered help | Later low users reached | People offered help with low use at day 90 | People left unflagged with low use at day 90 |
| --- | ---: | ---: | ---: | ---: |
| Day 3 | 44–46% | 50–66% | 69–89% | 38–55% |
| Day 7 | 56–57% | 67–84% | 74–92% | 22–46% |
| Day 14 | 58–59% | 73–92% | 77–96% | 11–40% |
| Day 30 | 59–60% | 77–97% | 80–99% | 5–34% |

Checking at two weeks would identify many people needing support. Discharging everyone whose use looks adequate at two weeks could still leave a substantial group unsupported. The authors separately report 98% of later nonadherent people **who implemented treatment** had low use by month one. Their text uses a restricted population. Table 2 alone supplies neither that subgroup’s paired classifications nor an exact whole-cohort sensitivity. [Reproducible joint bounds](early_flags.csv) · [Original results](https://doi.org/10.1136/thorax-2024-221763)

## Independent test of the forecasts

We froze predictions before opening the validation tables. Supplement Table S15 identifies **100 subsequent patients from 2019 and 100 from 2021 at one center**. The main text describes the group as being from 2021. We used the supplement’s stratified counts. Month-three adherence was 42/100 and 40/100 respectively, giving 59.0% low use overall (Wilson 95% CI 52.1–65.6%). In these new patients the original investigators assigned usage classes from days 1–14 only. Adding these classes to a refitted logistic model increased McFadden’s pseudo-R² from 0.067 to 0.475. It measures association and model fit. The new cohort’s class prevalences, unadjusted class-specific event counts and participant forecasts are unavailable. [Numeric forecast freeze](https://github.com/difflabai/alz-perturb-gan/commit/aa626ab62e9f74d78fbe35aa484ada2329d0ec87) · [Validation counts](validation_counts.csv) · [Adjusted odds and intervals](validation_odds.csv)

| Forecast | Predicted overall low use assuming original class mix | Error versus 59.0% observed | Derivation Brier score using class probabilities |
| --- | ---: | ---: | ---: |
| Carry original night-14 rates forward | 58.8% | −0.2 points | 0.110 |
| Original three-month class rates | 61.6% | +2.6 points | 0.097 |
| Pooled three-month rate | 61.6% | +2.6 points | 0.236 |
| ParticleGAN primary | 68.7% | +9.7 points | 0.112 |
| ParticleGAN challenger | 65.2% | +6.2 points | 0.105 |

The comparison against 59% evaluates a fixed prevalence forecast. Carrying forward the actual validation patients’ day-14 statuses would require their early counts. The risk model and the measured three-month class rates selected the same four of six patterns at the 50% outreach threshold. In the derivation distribution, those patterns account for about 68% of people. The primary exaggerated risk for people drifting down (99.8% versus 83%) and underestimated it for those whose use rose (8.0% versus 21%). The primary’s pooled forecasts at 750, 1,500 and 3,000 updates were 68.3%, 69.4% and 68.7%. Changing the draw seed changed its final forecast by less than 0.1 percentage point. The continuous readout still forecast 67.1%. The published validation regression found lower adjusted odds of adherence for each of the other patterns relative to consistently good use. It supplies no intercept or marginal event table from which to recover individual risks, Brier scores, sensitivity or outreach yield. [All seeds, readouts and checkpoints](scores.csv) · [Supplement pp. 60–61](https://pmc-oa-opendata.s3.amazonaws.com/PMC12015089.1/thorax-80-5-s001.pdf)

## How well does this transfer to cognitive impairment?

- In the Lille clinic cohort, 38/55 people with MCI averaged at least four hours of CPAP per night at three months. The investigators reported 34/55 remained adherent at 12 months. Seven percent had AD as the MCI etiology, 45% had vascular MCI and 82% had predominantly obstructive apnea. Good tolerance was reported in 75.7% of adherent and 38.5% of nonadherent respondents at three months. This was measured alongside device use. The three-month estimate of people needing support was **31%** (Wilson 95% CI 20–44%). By one year 21 people were below threshold, compared with 17 at three months. Thus **at least four** of the later low users would have been missed by contacting only the 17 early low users. Even perfect persistence of all 17 would reach only 81% of the 21. The margins permit between 4 and 21 new low users. If “remained” means every one of the 34 later adherers also adhered earlier, precisely four changed from adequate to low use. [Clinic report](https://doi.org/10.1007/s11325-024-02995-5) · [Every count table compatible with the two marginal totals](mci_transitions.csv)
- In Memories 2, 128/174 people with amnestic MCI and moderate-to-severe apnea averaged at least four hours during the first three months. **26%** were below threshold (95% CI 20–33%). A study partner and telehealth support were part of this setting. MCI criteria, support intensity and the simpler average-hours definition limit transfer of the UK estimates. Neither MCI cohort reports the six early usage classes with their three-month outcomes. The larger Memories 2 registry lists 327 enrolled, nonrandomized allocation and Digit Symbol Coding as primary. The public record had no posted results at this analysis. [Three-month results](https://pmc.ncbi.nlm.nih.gov/articles/PMC11007392/) · [Trial registry](https://clinicaltrials.gov/study/NCT03113461)
- In the earlier nonrandomized Memories 1 study, 54 of 68 people with MCI and OSA completed a year. Among 29 adherent and 25 nonadherent participants the adjusted processing-speed difference favored adherence (1.68 points, 95% CI 0.73–2.62). The primary verbal-memory difference was −0.55 (−3.90 to 2.81). For 42 with a study-partner CDR assessment, the adjusted odds ratio for improvement was 2.16 (0.38–12.42). The registry records why the investigators changed from randomized sham control to an adherence comparison. In a separate retrospective MCI cohort of 96, 28 progressed to dementia and progression time did not differ clearly across the three observed usage groups. People who can sustain device use can differ in health and support. [Memories 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC6402995/) · [Design change and posted outcomes](https://clinicaltrials.gov/study/NCT01482351?tab=results) · [Independent progression cohort](https://pmc.ncbi.nlm.nih.gov/articles/PMC7849660/)

## Does offering help change an outcome?

Tele-OSA randomized 1,455 people referred for suspected apnea and 556 were prescribed CPAP. Mean daily use at 90 days was 3.8 hours with usual care, 4.0 with web education, 4.4 with telemonitoring and automated feedback, and 4.8 with both. The corresponding Medicare adherence proportions were 53.5%, 61.0%, 65.6% and 73.2%. The cohort was much younger (mean age about 49 among those enrolled) than the dementia cohorts. Broadly offering feedback improved device use. How much extra benefit results from reserving it for model-selected patients with cognitive impairment remains unknown. [Tele-OSA randomized trial](https://pubmed.ncbi.nlm.nih.gov/28858567/)

An independent 227-person randomized trial compared motivational counseling, education and standard care. The first week’s use was measured before the intervention, with early use prespecified as a moderator. The treatment-by-use interaction had P = 0.008. Among people averaging 2 to under 6 hours that week, modeled use at one year was **4.12 hours/night with motivational counseling, 3.21 with education and 2.46 with standard care**. Among those using at least six hours initially, education yielded 5.91 hours versus 4.81 with either alternative. A risk of low use therefore answers a different question from the effect of a specific support program. A selection study in MCI could compare routine feedback with additional caregiver-supported troubleshooting, randomize the offer within early-use groups, and measure subsequent use, daytime functioning, mask burden and caregiver effort. [Randomized moderator study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3792382/)

## Sleepiness, memory and everyday function

| Population and comparison | Patient result | What it supports |
| --- | --- | --- |
| Mild-to-moderate Alzheimer’s with OSA, 52 people randomized to therapeutic or sham CPAP for three weeks | Cognitive composite improved 0.028 versus 0.008, standardized effect 0.11. The randomized comparison was inconclusive. Therapeutic CPAP reduced mean apnea–hypopnea index from 29.7 to 6.4 per hour in the reported active-treatment observations. | A marked improvement in breathing during sleep can accompany a small, uncertain cognitive contrast. |
| Clinical MCI and OSA, randomized 12-week CPAP/no-treatment crossover, 29 enrolled and 26 in cognitive models | Primary processing speed differed by +0.7 correct responses (95% CI −2.7 to 4.0). Primary set-shifting and inhibition were also inconclusive. Secondary delayed verbal recall favored CPAP by 1.7 of 15 words (0.4–3.0), whereas tertiary visual recall favored no treatment by 2.6 points (0.8–4.4). Mean CPAP use was 3.2 hours/night. | Verbal recall merits replication. Broad cognitive benefit and a benefit on independence remain open. |
| PREDICT, 278 people aged at least 65 with symptomatic OSA, CPAP plus best supportive care versus supportive care | The Epworth Sleepiness Scale favored CPAP by 2.1 points at three months (95% CI 1.3–3.0) and 2.0 at one year (1.2–2.8). Cognitive and daily-function measures showed no clear differences. | Reduced sleepiness is a measurable aim in older adults with symptomatic apnea. |

In the Alzheimer trial, the active arm used CPAP for 5.8 hours on nights used, on 73% of nights over the first three weeks. A quarter of participants dropped out before week six. The statistically significant +0.077 composite change pooled time on active treatment after the sham group crossed over. This comparison also includes time and repeat testing. A linked sleepiness report found Epworth scores fell from 8.89 to 6.56 over the first three active weeks. This was a within-arm change. The MCI crossover also found an uncertain sleepiness difference (+0.3, −0.9 to 1.5) and poorer questionnaire-rated sleep quality on CPAP (+1.5 PSQI points, 0.4–2.6). Comfort and actual use belong beside sleepiness and cognitive outcomes at follow-up. [Alzheimer sham-controlled trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC2585146/) · [Linked sleepiness analysis](https://doi.org/10.1111/j.1532-5415.2006.00694.x) · [MCI crossover trial, Table 2](https://doi.org/10.1164/rccm.202111-2646LE) · [PREDICT outcome report](https://www.ncbi.nlm.nih.gov/books/NBK299277/)

## Reproduction

The frozen ALZ Unified v17 recipe and current release check used ParticleGAN 0.16.2. Training visits each of the six class labels under the released conditional harness. A grid of 100 units represents each published percentage as binary probability mass. These units carry no participant IDs or biological sample-size meaning. The primary readout counts draws above zero. Stored archives contain generator, critic and prior weights, draws and both readouts. Scores at 750, 1,500 and 3,000 training updates are saved for both seeds and sampling repeats. The joint bounds use linear-fractional programming with four possible early/late cells per class. Class proportions may vary by ±0.05 percentage point and class-specific rates by ±0.5 point. The five feasibility bounds for each timing are optimized separately. [Frozen protocol and source amendment](PROTOCOL.md) · [ALZ formulation](../replication_priorities/inputs/formulation.json) · [Model states](weights/)

Run from the repository root with the pinned model runtime, SciPy, Matplotlib and Poppler installed. Without a write flag the data and model commands verify the committed results. Supply `--xml PATH` or `--pdf PATH` for the two corresponding hash-verified local sources.

```sh
study=research/cpap_early_support
python -B "$study/source.py"
for variant in primary challenger; do
  for seed in 22 251; do
    python -B "$study/fit.py" "$variant" "$seed"
  done
done
python -B "$study/forecast.py"
python -B "$study/validation.py"
python -B "$study/evaluate.py"
python -B "$study/plot.py"
```
