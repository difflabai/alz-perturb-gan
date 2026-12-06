# Who maintains cognition and daily function while taking the rivastigmine patch?

Park and colleagues enrolled 300 patients with mild to moderate Alzheimer’s dementia at 20 Korean centers. Participants started the rivastigmine patch at 4.6 mg/24 hours with a target of 9.5 mg/24 hours. We linked daily function (ADCS-ADL) and cognition (ADAS-cog) within each of the 198 people in the published efficacy workbook. The endpoint follows the authors’ week-24 analysis with last observations carried forward where applicable. Any decline on either scale counted, so a one-point difference could change a person’s classification. [Park trial and workbook](https://doi.org/10.1371/journal.pone.0182123)

| Outcome compared with baseline | People |
| --- | ---: |
| Maintained both daily function and cognition | 82 |
| Maintained daily function only | 42 |
| Maintained cognition only | 39 |
| Declined on both | 35 |

Among the 300 enrollees, assigning all 102 unassessed people either outcome gives a range of 27.3% to 61.3% maintaining both measures. In the workbook, 58/136 with minimal MRI white matter hyperintensities and 24/62 with moderate changes maintained both. The assessed difference was 3.9 percentage points in favor of the minimal group. Accounting for all exclusions permits a difference from −31.4 to +36.6 points. We used the subgroup counts in the results and workbook. The abstract lists 46 for the moderate group. The investigators reported 44 permanent discontinuations among patients with adverse events, including 36 for skin irritation. [Joint outcomes](clinical.csv) · [Missing-outcome bounds](wmh_comparison.csv) · [Trial safety results](https://doi.org/10.1371/journal.pone.0182123)

All participants received the patch. Their risk of decline during therapy cannot identify their outcome without it. Separately, the randomized IDEAL study supports an average symptomatic effect of the 9.5 mg/24 h patch versus placebo, and its activities-of-daily-living analysis found better total scores at 24 weeks. Choosing treatment based on MRI severity would require a randomized comparison within severity groups. [IDEAL](https://pubmed.ncbi.nlm.nih.gov/17646619/) · [Randomized daily-function analysis](https://pubmed.ncbi.nlm.nih.gov/21282280/)

## Predicting decline during therapy

The model used baseline daily function, cognition and MRI severity. We kept 20 subject-code prefixes intact, with nine in development (99 people) and eleven in validation (99 people). Prefixes serve as a proxy for sites because the release lacks a crosswalk. At 33 hypothetical follow-up slots, ParticleGAN identified 24 of 61 people with decline. Logistic regression identified 25, and the prevalence-only ranking identified 19. These data cannot determine whether extra follow-up would avert a decline.

| Probability model | Brier score | Log loss | Shortfalls among prioritized reference patients |
| --- | ---: | ---: | ---: |
| Training prevalence | 0.240 | 0.674 | 19/33 |
| Training-patient kernel | 0.272 | 0.806 | 24/33 |
| Logistic regression | 0.227 | 0.652 | 25/33 |
| ParticleGAN (primary) | 0.230 | 0.652 | 24/33 |


Lower Brier score and log loss indicate better probability estimates. The frozen rule required lower losses than all three comparators with paired 95% intervals excluding zero and at least as many captured shortfalls as logistic regression. ParticleGAN did not meet the rule. The clinical score and capacity have only been evaluated retrospectively. [Full scores](scores.csv) · [Paired intervals](paired_errors.csv) · [Selection result](selection.csv)

## Reproduction

All fits use the ALZ Unified v17 participant trainer, ParticleGAN 0.16.2, 64 particles, 3,000 updates, two seeds and 4,096 draws per fit. Development data determine standardization and fitting. The model reads development features and outcomes plus a separate validation table containing only keys, partition and baseline inputs. The validation outcomes and assigned arms enter scoring after the forecast is frozen. At each seed the two specified transport settings produced identical generator, critic and prior states and identical forecasts in this study. Thus they contribute two seed runs’ worth of variation. [ALZ formulation](../patient_outcomes/formulation.json) · [Fit receipts](fits) · [Variant comparison](variants.csv) · [Protocol](PROTOCOL.md)

Run from the repository root in the pinned Python environment. The source download is verified by SHA-256. The combined replay checks the registered studies and their saved outputs. To refit separately, run `python research/activity_outcomes/train.py fit primary 22` after preparing the inputs in a new checkout. Repeat for both seeds and variants.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt openpyxl==3.1.5
python -B research/verify_formulation.py --check-pypi
python -B research/activity_outcomes/train.py prepare
python -B research/activity_outcomes/train.py freeze
python -B research/activity_outcomes/analyze.py
python -B research/activity_outcomes/clinical.py
python -B research/activity_outcomes/variants.py
python -B research/activity_outcomes/test_study.py
python -B research/replay_treatment.py
```
