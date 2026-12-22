# Did we predict slower decline with donanemab?

**Our first model predicted faster loss of daily skills with donanemab. It was wrong in the larger trial.** People with early symptomatic Alzheimer’s lost skills in both groups. On average, those on donanemab lost less.

## What happened to people?

In [TRAILBLAZER-ALZ 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC10352931/), people on donanemab lost **4.42 points** on a 59-point daily activities scale over 76 weeks. People on placebo lost **6.13**. The adjusted difference was **1.70 points** (95% interval 0.84 to 2.57). That shows slower decline on this scale. It doesn’t tell us how many people kept living independently.

**Harms are part of the result.** Scans showed brain swelling or fluid buildup in 205 people (24%) on donanemab and 18 (2.1%) on placebo. Of those, 52 on donanemab and none on placebo had symptoms during the study. These rates describe the trial regimen. The [current US label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=190352d4-ef62-4679-b4fa-e846e2766afa) describes a different starting schedule and MRI monitoring.

## Where our forecast failed

We used the trial’s thinking scores and a measure of how much RNA linked to its target differed between brain tissue groups. We left the whole drug family out when fitting the relationship to daily skills. The first model learned the wrong direction. Giving real trials half the weight in the final step corrected it but still underestimated the difference. A simple calculation using only real trial results also got the direction right.

![Daily skills at 76 weeks. Predicted −0.62 and −0.87 points, revised to +0.27 and +0.37. Observed +1.71 and +1.22. Smaller trial uncertain.](../../../docs/target-forecast.svg)

We subtracted the posted group averages in the [larger](https://clinicaltrials.gov/study/NCT04437511?tab=results) and [smaller](https://clinicaltrials.gov/study/NCT03367403?tab=results) trials. These rounded values differ slightly from the published adjusted comparisons. The [smaller trial](https://www.nejm.org/doi/full/10.1056/NEJMoa2100708) reported **1.21 points** (−0.77 to +3.20), leaving room for no effect.

## What the extra data bought us

Knowing the target added **14 comparisons for 11 more drugs**. We could test 40 of 41 comparisons using targets, structures or both. Five drugs shared the same amyloid feature. Five shared the same tau feature. Our model had no way to distinguish two drugs with identical features and identical thinking scores.

**What changed after retraining?** In a separate check, we excluded five trials with small groups or mismatched counts. The new forecasts were about **1.02 and 1.42 points** in favor of donanemab. Across the remaining 19 drugs with targets the model’s average error was about 3% lower than using similar studies. That advantage went away when we left the amyloid family out of the score. The two runs also lost individually.

**What to check next.** Look for independent trials reporting both daily tasks and thinking on the same schedule, including people who stopped treatment. Compare harm and benefit at the same stage of disease. The [candesartan comparison](MEMORY_PRESSURE.md) is a separate question about people with high blood pressure and mild cognitive impairment. It still lacks a clear daily-life benefit.

---

**What we tested.** We revisited published trials whose outcomes were already known. ParticleGAN learned from measured studies and generated examples for the first forecast. After seeing the errors we tried giving both sources equal weight in the final calculation. Neither approach cleared our threshold for a fresh validation study.

[Methods, controls and retest](TARGET_FORECAST_METHODS.md) · [Every forecast](target_forecast/mix/comparisons.csv) · [Earlier CellGemma structure test](MOLECULE_FORECAST.md) · [Back to the illustrated report](https://difflabai.github.io/alz-perturb-gan/#target-forecast)
