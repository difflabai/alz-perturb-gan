# Reproduce the health exam comparisons

This is descriptive statistical analysis of public US National Health and Nutrition Examination Survey files. Follow the [NCHS data user agreement](https://www.cdc.gov/nchs/policy/data-user-agreement.html). Keep files outside this repository. Do not try to identify people. The scripts join public modules only within a survey cycle and output aggregates. Counts under ten in our participant summaries are shown as <10. The official codebook frequencies are reproduced separately.

## What was known when

The [plan](https://github.com/difflabai/alz-perturb-gan/blob/f4f3649490ac26ed75e7b0fc80fe683668c06dee/research/treatment/survey_exams/PLAN.md) and group file were saved after looking at drug and user counts. This is retrospective. We knew earlier survey, [lab](../plasma_review/current.csv) and [trial](../other_trials/medicines.csv) results. We saved [pair selection](https://github.com/difflabai/alz-perturb-gan/blob/c7e8c3043cc342c106c0a283418e2f9c3407bf0f/research/treatment/survey_exams/pairs.csv) before computing the new differences. Comparisons that fail a check remain in the denominator. No pair was added after seeing differences.

**Reader correction.** The first run of pandas 1.5.3 decoded some SAS transport zeros as 2⁻²⁶⁰. This made zero examination weights appear positive and valid hip scans appear invalid. We mapped this one value to zero across the selected fields, verified against a second implementation, and reran the original rules. This removes two lung pairs at the initial user count check (glimepiride and lorazepam). Across projects 42 of 68 pairs cleared the count check, down from 44. The two other projects kept the same pairs but lost some users. Primary comparisons stayed fixed. We also reran the older [losartan analysis](https://github.com/difflabai/osteoporosis-perturb-gan/tree/main/research/treatment/bone_exposure).

The two readers agree across all selected fields. We checked exam response totals and categorical counts against the published codebooks.

## Inputs and safeguards

- [Pinned XPT files, CDC URLs and documentation](sources.csv) and [frequencies from the exam codebooks](codebook.csv). D, E, F, G, H and J begin in 2005, 2007, 2009, 2011, 2013 and 2017. Each covers two years. [Survey weights](https://wwwn.cdc.gov/nchs/nhanes/tutorials/weighting.aspx) represent equal periods after dividing WTMEC2YR by cycle count. We estimate weighted differences among comparable users. They are not national prevalence estimates.
- [Groups](groups.csv) are approximate alternatives within medication classes. Count an exact name with RXDUSE = 1 and 180–36,500 reported days. Any other record in the group disqualifies the person for it, including a combination or a short course. Clinical indication, dose, active exposure and past switches remain uncertain. Exact generic names miss some synonyms. We cannot assume everyone fits the same diagnosis or uses the same formulation.
- [Survey-specific selection](design.json) and [exam fields](select_users.py). For lungs, require SPXNSTAT = 1, both quality grades A/B, positive volumes and a known current or former smoking category. For hip scans require DXAFMRST = 1, DXXFMBCC = 0 and both densities positive. For memory require CFDCCS = 1 and all four recalls from 0 to 10. The closer subgroups in [results](results.csv) use a qualifying post-inhaler test, OSQ060 or PFQ057, respectively. PFQ057 asks about limitations, without establishing a dementia diagnosis. We did not test for efficacy in these subgroups.
- [Response](response.csv) shows who had an exam, with sparse subgroups withheld. Missing exams may depend on the outcome. Weights do not solve this. The missing-exam scenario assigned each group's missing scores its observed average plus or minus half an observed standard deviation in opposite directions. It used a new fit without test language on all eligible users. The scenario is illustrative.
- [Fitted comparisons](exams.py) use a logistic ridge penalty fixed before looking at results. The penalty is one half the sum of squared standardized slopes. Predictors include all observed indicators for categorical levels, missing indicators for variable continuous measures and coded unknowns. For lung comparisons, smoking intensity uses recent days smoked times cigarettes per day divided by 30, or cigarettes per day before quitting. Years since the last regular smoking age and duration use reported ages. They can be missing or approximate. Co-medication flags cover the listed groups.
- We draw on [overlap weighting](https://scholars.duke.edu/publication/1249925). Survey weights sum to the pair size for fitting. The multiplier for each person is the fitted probability of taking the other medicine. Regularization means we must check [actual balance](balance.csv). Standardized differences use the square root of the average of the two pre-adjustment survey-weighted variances. Effective sample size is the square of the weight sum divided by the sum of squared weights.
- For [variance](https://wwwn.cdc.gov/nchs/nhanes/tutorials/varianceestimation.aspx) we linearize both weighted means and the fitted probability model including the normalization of the penalty. Median fills, scaling and sample selection are fixed. We sum contributions by masked cluster, including zero contributions outside the comparison. Within each stratum we center these sums and multiply the sum of squares by m/(m−1) for m clusters. We use a t interval with contributing clusters minus contributing strata degrees of freedom. Intervals are approximate, unadjusted for multiple comparisons and do not include bias from unobserved differences.
- [Sensitivity details](details.csv) include separate periods and longer use. The [additional checks](sensitivity.csv) dropping a cluster at a time or using equal starting weights were designed after seeing the results. The main p values use Holm adjustment within each project's planned pairs, including p = 1 for withheld pairs. We did not adjust across projects. The exploratory results reuse comparators and survey participants. They are not independent replications. [Design limitations for people already taking a medicine](https://encepp.europa.eu/encepp-toolkit/methodological-guide/chapter-4-study-design_en) apply.
- [Medicine coverage](medicines.csv) counts an unresolved drug once if either side matched by exact generic name. A trial link means a prior or additional comparison in the trial ledger. The cell field counts any [separate test](../cell_checks/lookup.csv). Neither guarantees a useful measurement. [Model coverage](coverage.csv) takes frozen ParticleGAN 0.18.1 and other lists as given. We did not train on the survey.

## Run

Use Python 3.11, pandas 1.5.3, NumPy 1.26.4 and SciPy 1.16.0. The independent file check additionally uses pyreadstat 1.2.8. From this folder, set NH to a cache directory outside the project. Omit --download if already cached. Without --write, scripts compare generated tables to the saved ones. Input hashes are checked before reading data. No single-person output is required.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B select_users.py "$NH" --download
python -B verify.py "$NH" --second-reader
python -B exams.py "$NH"
python -B audit.py "$NH"
python -B -m unittest test_exams
sha256sum -c SHA256SUMS
cd ../../..
python -B research/build.py --check
python -B research/test_charts.py
```
