# Does strategy coaching improve delayed recall in amnestic mild cognitive impairment?

Six months after ten online training sessions, 11 of 21 people receiving memory-strategy coaching submitted fewer wrong answers while keeping at least as many correct submissions. Ten of 22 people receiving equal-duration vocabulary and verbal fluency exercises did the same. In this trial the average difference in delayed-recall improvement was small. A model targeting limited coaching places gave a positive signal, sensitive to how the comparison accounted for treatment assignment. [Randomized trial](https://doi.org/10.3390/healthcare12101019) · [Participant data](https://doi.org/10.17632/s24bb5p42t.1)

## What people remembered

Participants recalled four names and reproduced four figures after a delay of 5–10 minutes. After answering each item they chose whether to count it. The study awarded one point for a correct submission, subtracted one for a wrong submission and gave zero for a withheld answer. This makes it possible to detect whether an apparent gain came from recalling more or withholding more. Five of 50 randomized people did not finish training and are absent from the data. Two more lacked six-month outcomes. The researcher who delivered training and scored the tests knew the assignments. [Study methods](https://pubmed.ncbi.nlm.nih.gov/38786429/) · [Frozen evaluation](PROTOCOL.md)

| Paired six-month outcome | Strategy coaching (21) | Cognitive exercises (22) |
|---|---:|---:|
| Mean net points, baseline → six months (−8 to +8) | 4.48 → 5.90 | 3.50 → 5.14 |
| Change in correct answers, whether submitted or withheld | +1.00 | +0.91 |
| Change in correct answers submitted | +1.05 | +0.91 |
| Change in wrong answers submitted | −0.38 | −0.73 |
| Fewer submitted mistakes while preserving correct submissions, among those with an initial mistake | 11/16 | 10/19 |

The coaching-minus-exercise difference in net **change** was −0.21 points (95% bootstrap interval −1.66 to +1.21). Adjusting the six-month score for baseline gave +0.25 (95% interval −1.19 to +1.70). Allowing all missing outcomes and the five unavailable baselines their full possible ranges gives a change difference from −3.92 to +3.76 across all 50 randomized people. Both arms received active training and repeated the memory assessment. The cohort had amnestic multidomain MCI. The study did not establish Alzheimer pathology, measure dementia prevention or follow independent performance at home. [Measured outcomes](arm_outcomes.csv) · [Arm contrasts](contrasts.csv) · [Adjusted comparison](adjusted_effect.csv) · [Missing-outcome bounds](missing_bounds.csv)

![Observed change in incorrect and correct delayed-recall submissions by trial arm](delayed_recall.png)

Each dot is a person. Bars show mean changes. Fewer errors and more correct submissions are favorable. The denominator for the paired response excludes people with no initial mistakes only in the last table row. [Response counts for every visit](reliable_improvements.csv)

## Which cognitive task accounts for the difference?

The trial averaged wrong submissions across seven tasks. In all 43 complete six-month records we reproduced that average from the source counts. The groups averaged 17.29 versus 28.55 wrong submissions summed across the seven tasks. The 64-card executive-function task accounted for 7.86 of that 11.26 difference (70%). Across the eight delayed-recall items the difference was 0.14 errors. The tasks offer different numbers of opportunities to make an error. The pooled result gives little information about later recall of names or figures on its own. [Task-by-task results](task_errors.csv) · [Reconstruction](aggregate_check.csv)

In Table 5, the published mean ranks on overall wrong submissions appear interchanged. From the deposited group codes, the mean ranks are 15.90 for coaching and 27.82 for exercises. The table assigns 27.82 to coaching and 15.90 to exercises. The statistic reproduces (H = 9.70), the lower raw count favors coaching, and the separate card-sorting row reproduces with the published group order. This affects the reading of one row while preserving the underlying group difference. [Published Table 5](https://www.mdpi.com/2227-9032/12/10/1019) · [Source-count audit](task_audit.py)

## Can the model allocate coaching places?

We saved two predictions for each of 45 people before opening individual six-month outcomes. To forecast each person's score under each program, we trained only on other people's baseline and three-month results. The only predictors were the numbers of correct and wrong submissions at baseline. The model allocated 15 coaching places by predicted additional benefit. This capacity and the numerical advancement thresholds were research choices. [Frozen forecasts](https://github.com/difflabai/alz-perturb-gan/commit/cc21ec6) · [Participant offers](priorities.csv)

- The primary analysis estimated **0.93 extra net recall points per eligible person** for the model's allocation versus offering 15 places at random (conditional 95% interval +0.25 to +1.62). Choosing the largest initial error count gave −0.77, and selection by the arm-specific regressions gave −0.18. Each of the 15 people selected by the model had a six-month assessment. Ten had received coaching and five exercises. Their average changes were +2.0 and +0.4 points. Among the other 28 assessed, those changes were +0.91 and +2.00. [Allocation comparisons](policy_values.csv) · [Counts and scores within groups](selected_group_outcomes.csv)
- The unequal allocation in the selected group matters because both arms improved on the repeated test. Centering on the common change gave +0.55 (−0.003 to +1.14). Adding adjustment using the frozen regressions gave +0.57 (−0.02 to +1.17). Standardizing the within-group comparisons gave +0.60 (−0.06 to +1.28). These exploratory estimates put the gain closer to half a point, with intervals spanning zero. They do not incorporate uncertainty from training a new rule in another cohort. [Sensitivity estimates](selection_sensitivity.csv)
- Absolute forecast error was 1.97 points for the ensemble and 2.04 for regression. The 0.07-point gain fell short of the prespecified 0.5. Among 13 people with the common starting profile of seven correct and one wrong submission, the models trained on different folds offered a place to eight. Fresh generator noise changed one of the 15 places in expectation. The frozen rule did not qualify to guide referral. [Forecast errors](forecast_errors.csv) · [Profile consistency](baseline_profiles.csv) · [Equal places per fold and missing outcomes](capacity_sensitivity.csv) · [Decision](decision.csv)

## What would change care?

A separate trial, ASPIRE, directly assessed everyday activities that had not been practiced. Immediately after treatment, 32.5% of those activities improved by a clinically meaningful amount with strategy training versus 30.6% with brain education, without a clear group advantage. Those percentages count activities. In a different trial of 40 people with amnestic MCI and their partners, instruction in using a notebook and calendar produced better daily memory functioning than simply supplying the calendar, with a benefit measured through eight weeks. For someone seeking help with appointments or daily tasks, that supplies a task-specific intervention and outcome to test. Durable individual benefit and the value of model-guided access remain open. [ASPIRE trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC11573849/) · [Memory Support System trial](https://pubmed.ncbi.nlm.nih.gov/22678947/)

## Reproduction

The analysis uses Grigoria Bampa's public version 1 SPSS file under CC BY 4.0. The [reader](recall_data.py) verifies its SHA-256, imports only the requested time points and checks the scoring identities. Recalculating wrong submissions as total less correct submissions changed no score. Three held patient folds and two arms, two Unified v17 settings and two seeds produced 24 fits. The settings gave identical checkpoint draws at matching seeds. All states contain training IDs, a digest and 4,096 draws per checkpoint. The package verifier checks the current PyPI wheel and the exact ALZ formulation. [Dataset and license](https://data.mendeley.com/datasets/s24bb5p42t/1) · [Formulation](../replication_priorities/inputs/formulation.json) · [Reconstructed scores](source_sensitivity.csv)

From this directory, with Python 3.11 and the [pinned dependencies](requirements.txt), run the commands below. The default compares results with the archived arrays and tables. All 24 ParticleGAN 0.16.2 fits reproduced every stored array from an independent dataset download. Reloading each model reproduces its final draws before testing new noise.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
recall_cache=/tmp/alz-metacognitive-recall
python -B fit_recall.py "$recall_cache" --jobs 4
python -B predict_recall.py "$recall_cache"
python -B evaluate.py "$recall_cache"
python -B task_audit.py "$recall_cache"
python -B capacity.py "$recall_cache"
python -B selection_check.py "$recall_cache"
python -B figure.py "$recall_cache"
```
