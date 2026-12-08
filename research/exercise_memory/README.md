# Does predicted memory identify who gains from adding supervised exercise?

Seven of 15 people improved delayed recall by at least one point with supervised exercise added to cognitive training and diet. Seven of 15 improved with training and diet alone. The estimated difference in six-month delayed recall change was **+0.33 points** (95% CI −0.61 to +1.27). ParticleGAN and ridge regression tied on the estimated benefit of directing 15 exercise places. These data give no basis to allocate places by predicted recall. A larger replication could test the signal on the broader memory battery and measure what participants can do in daily life. [Randomized contrasts](randomized_contrasts.csv) · [Frozen model versus simple rules](prioritization.csv)

## What the trial measured

Chatterjee and colleagues randomized 60 older adults in New Delhi with subjective cognitive concerns and a Clinical Dementia Rating (CDR) of zero. All four groups contributed 15 paired records. Cognitive training was computer based. The exercise group added supervised aerobic and resistance sessions twice weekly for six months. Health advice included suggested mental activities and follow-up contact. The authors reported full adherence and no adverse effects. The workbook provides no participant-level harms or independent daily-activity measure. All CDR scores were zero before and after. The study measured performance on memory tests in this population. Alzheimer’s disease status and prevention of future dementia were unmeasured. [Trial and supplementary workbook](https://doi.org/10.1371/journal.pone.0276986)

| Randomized group | Delayed recall, before → after | Gained ≥1 point | Total PGI memory change |
|---|---:|---:|---:|
| Cognitive training | 8.40 → 8.93 | 7/15 | +8.87 |
| Training and diet | 7.73 → 8.27 | 7/15 | +7.73 |
| Training, diet and exercise | 8.73 → 9.60 | 7/15 | +13.73 |
| Health advice | 8.20 → 8.13 | 3/15 | +1.27 |

Five people in the exercise group and one in the training-and-diet group started at the forecast ceiling of 10. At follow-up the counts were nine and one. The balanced randomization test gave p = 0.584 for the difference in delayed recall change. Adjusting for baseline recall yielded +0.81 points (HC3 95% CI −0.10 to +1.73). The secondary total memory battery favored added exercise by 6.00 points (95% CI +1.77 to +10.23). Immediate recall differed by +0.67 (−0.25 to +1.58) and the Hindi Mental State Examination by −0.33 (−0.92 to +0.26). These secondary intervals have no multiplicity adjustment. The trial establishes no patient-important threshold for these differences. [Workbook arm summaries](arms.csv) · [Overall effect and adjustment](exercise_effect.csv)

## What inference added

We froze the design at `32833fc`, trained only on the 15 cognitive-training participants for the primary comparison, and used the 15 health-advice participants for a separate sensitivity analysis. Each model learned the joint distribution of baseline delayed recall, the rest of the baseline memory score, and later delayed recall. We estimated an expected score for each new person from the nearest 128 of 4,096 generated baseline profiles per seed. We pushed scores and equal-capacity priorities for all 30 comparison participants at `7457b5a` before reading their follow-up measurements. The trial’s published qualitative conclusions were known. This is a retrospective participant-level holdout. [Protocol](PROTOCOL.md) · [Archived forecasts](forecasts.csv)

| Prespecified rule | Mean absolute forecast error with training and diet | Error with exercise added | Extra recall points per eligible person vs random allocation (95% CI) |
|---|---:|---:|---:|
| Uniform allocation, training mean forecast | 0.90 | 0.67 | 0 by definition |
| Lower baseline recall first | 0.67 | 1.00 | +0.06 (−0.42 to +0.54) |
| Ridge regression | 0.73 | 0.73 | +0.10 (−0.39 to +0.59) |
| Three nearest real training participants | 0.84 | 0.64 | +0.07 (−0.42 to +0.56) |
| ParticleGAN, frozen primary | 0.86 | 0.80 | +0.10 (−0.41 to +0.61) |

The ParticleGAN–ridge difference at equal capacity was **0.00 points per eligible person** (95% CI −0.19 to +0.19). The prespecified threshold to justify testing model-guided targeting was +0.25 with a positive lower interval. Centering gains on the source arm’s measured change gave −0.21 (−0.39 to −0.04) against ridge. A prognosis can identify low future scores even when the treatment cannot change them. Randomized assignments identify the group-level comparison. We did not observe both treatment outcomes for any person. [Forecast errors](forecast_error.csv) · [Policy contrasts and sensitivity](prioritization.csv)

Eight of the model’s 15 priority participants had actually received exercise. Their mean gain was 1.38 points. The seven priority participants assigned training and diet gained 1.00. Among the others the corresponding gains were 0.29 (seven people) and 0.13 (eight). The reported policy value weights each randomized arm over its full denominator of 15. The priority subgroups are too small to establish individual benefit. [Slot counts and observed gains](slot_outcomes.csv)

On the nearer comparison arm, primary forecast error was 1.06, 0.85 and 0.86 at 750, 1,500 and 3,000 updates. The health-advice model had 1.02 points of error there at 3,000 updates. Both configured ParticleGAN variants produced identical archived arrays for a given source and seed. The 4,096 generated examples per seed summarize a fitted distribution. The biological sample remains 15 people per arm. Restoring weights exactly reproduced the saved final draws and forecasts. Drawing with a fresh seed shifted expected scores by 0.02 points on average and exchanged one of 15 primary places. [Checkpoint results](forecast_error.csv) · [Inference replay](redraw.csv)

## Source discrepancies and external checks

The supplement gives follow-up delayed recall of 12 in cognitive-training row 4, above the protocol’s forecast ceiling of 10. The primary fit kept the supplied observation. Its group mean of 8.93 differs from the article’s 8.80. The exercise and training-and-diet delayed recall means agree with the paper within rounding. Some totals and immediate recall means differ. For example, the exercise group’s total in the workbook goes from 84.07 to 97.80, compared with 82.80 to 97.53 in the article. The workbook yields a +6.00-point add-on contrast on total memory, and the printed means imply +7.13. The reason for the discrepancies is unknown. [Source workbook](https://journals.plos.org/plosone/article/file?type=supplementary&id=info:doi/10.1371/journal.pone.0276986.s003) · [Published tables](https://doi.org/10.1371/journal.pone.0276986)

As a post hoc check we changed that one training score from 12 to 10 and refit both primary seeds. Five of 15 exercise priorities changed. Against random allocation the estimate moved from +0.10 to −0.03 points (95% CI −0.57 to +0.51). Against ridge it was −0.13 (−0.50 to +0.24). The sensitivity strengthens the case for using the measured treatment comparison and collecting better training data before using predictions to choose participants. [Sensitivity forecasts](capped_forecasts.csv) · [Policy estimates](capped_contrasts.csv)

In MEDEX, 585 older adults with subjective cognitive concerns were randomized in a factorial trial. Six-month episodic memory differed by +0.07 SD with exercise (95% CI −0.04 to +0.17). Functional cognitive capacity showed no significant advantage. The registry counted serious adverse events in 30/282 people in exercise-containing arms and 23/303 in arms without exercise over follow-up. These counts combine causes. [MEDEX randomized trial](https://jamanetwork.com/journals/jama/fullarticle/2799406) · [Registered safety denominators](https://clinicaltrials.gov/study/NCT02665481?tab=results)

In US POINTER, 2,111 at-risk adults were randomized to a structured or self-guided multidomain program. The structured package improved global cognition by 0.029 SD/year (95% CI 0.008 to 0.050). The corresponding episodic-memory difference was 0.009 SD/year (−0.019 to +0.037). Investigators counted 151 versus 190 serious adverse events ascertained at study visits, of which nine versus two were judged intervention related. The trial assessed a whole package and cannot isolate exercise. The primary report left functional relevance for further assessment. [US POINTER randomized trial, Tables 2 and eTable 5](https://doi.org/10.1001/jama.2025.12923)

## Reproduce

From this directory, use the repository’s pinned ParticleGAN, NumPy and PyTorch environment with pandas, openpyxl, SciPy, scikit-learn and statsmodels installed. The workbook download is public and hash checked. Default commands verify tracked results. The primary fit checks the installed source files against the current PyPI wheel and enforces the ALZ Unified v17 specification. Only the post hoc sensitivity changes a source value.

```sh
cache=/tmp/misci-memory
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B fit.py "$cache" --jobs 8
python -B forecast.py "$cache"
python -B score.py "$cache"
python -B verify.py "$cache"
python -B source_sensitivity.py "$cache"
python -B verify.py "$cache" --capped
```
