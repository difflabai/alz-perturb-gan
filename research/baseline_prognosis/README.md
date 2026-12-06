# Does adding exercise and cognitive training preserve delayed recall in people with memory concerns?

In E.Mu.N.I., 128 older adults with subjective cognitive decline were randomized and 114 had one-year results. Adding exercise and cognitive training to diet advice and tramiprosate yielded an adjusted 0.73 additional words recalled (95% CI −0.16 to 1.62). The trial leaves the added memory benefit uncertain.

The partial intervention offered dietary education and tramiprosate 100 mg/day. The multilevel program added physical exercise and computerized cognitive training. The active control received health education. The direct multilevel-versus-partial comparison isolates the added training bundle. Both trial arms received the supplement and diet intervention. The trial enrolled people with subjective concerns and broadly intact baseline cognition. It provides no estimate of incident dementia or preserved independence. [Trial design and allocation](https://pubmed.ncbi.nlm.nih.gov/31749018/) · [Trial results](https://pubmed.ncbi.nlm.nih.gov/40366507/) · [Released workbook and data dictionary](https://doi.org/10.5281/zenodo.15315692)

Participants improved by 1.44 words in the multilevel arm, 0.65 in the partial arm and 0.97 with health education. Among completers, 19/39 in the multilevel group and 19/40 in the partial group both recalled at least one more word and reported fewer everyday memory difficulties. The published trial recorded an attention/executive benefit with the multilevel program. Self-reported concerns declined most in the partial-intervention arm. The joint event is exploratory and one word is a descriptive cutoff. [Participant events](events.csv) · [Secondary measures](secondary.csv) · [Primary publication](https://doi.org/10.1007/s40520-025-03062-z)

The public follow-up table covers 39/44, 40/44 and 35/40 randomized participants in the multilevel, partial and education groups. Allowing every missing recall score to range from 0 to 15 puts the all-randomized multilevel-minus-partial follow-up difference between −0.84 and +2.23 words, before sampling uncertainty. The workbook lacks participant-level adverse-event outcomes. [Missing-outcome bounds](attrition.csv) · [Baseline trial counts](https://pubmed.ncbi.nlm.nih.gov/31749018/)

## How much does baseline function explain?

The endpoint was number of words recalled after a delay at one year. ANCOVA adjusted for baseline delayed verbal recall and baseline MMSE. Positive differences favor the first arm. The intervals use HC3 robust standard errors. They describe complete records and do not correct for selection, multiple outcomes or missing participants.

| Comparison | Difference in change (95% CI) | Baseline-adjusted difference (95% CI) |
|---|---:|---:|
| Multilevel program versus Health education | 0.46 (-0.60 to 1.53) | 0.63 (-0.38 to 1.65) |
| Partial program versus Health education | -0.32 (-1.37 to 0.73) | -0.10 (-1.21 to 1.00) |
| Multilevel program versus Partial program | 0.79 (-0.14 to 1.71) | 0.73 (-0.16 to 1.62) |

Thirty-three of 39 multilevel participants had baseline profiles within the range jointly observed for recall and MMSE in the partial group. Among those 33, equally good matches gave mean differences in change of +0.27 to +0.91 words. The continuous interaction with baseline recall also included zero. This trial cannot identify a baseline score at which the added training preserves memory. [All clinical contrasts](effects.csv) · [Baseline overlap and matching sensitivity](overlap.csv)

## Did ParticleGAN improve prognosis?

The test forecast each reserved comparison participant’s follow-up using only pretreatment measures. Each fold’s training data contained comparison participants from the opposite fold. The analysis used 35 distinct comparison participants across the two test folds. A participant’s post-treatment outcome never entered their own forecast. Errors below are in words recalled. Smaller values indicate more accurate forecasts. [Errors by fold](scores.csv) · [Arm-level differences after prognostic adjustment](residuals.csv)

| Forecast | Mean absolute error | Root mean squared error |
|---|---:|---:|
| Carry baseline forward | 2.06 | 2.60 |
| Baseline plus mean control change | 1.99 | 2.62 |
| Mean control follow-up | 2.69 | 3.38 |
| Linear regression | 1.96 | 2.50 |
| Kernel on the observed controls | 2.38 | 3.12 |
| ParticleGAN primary | 2.28 | 3.09 |
| ParticleGAN challenger | 2.28 | 3.09 |

The primary model failed the requirement to beat every simple method on both metrics overall and in each fold. For each paired seed in both folds, the primary and challenger yielded exactly equal generator, critic and prior tensors. Their agreement provides no independent confirmation. The models estimate prognosis under comparison care. Identifying who benefits from assignment requires a credible treatment interaction. [Model decision](decision.json) · [Paired tensor comparisons](fit_comparison.csv) · [Interaction estimates](effects.csv)

## Reproduction

The two seeds (22 and 251) and two configurations use the shared ALZ Unified v17 trainer on ParticleGAN 0.16.2 for 3,000 updates each. Install the study requirements, then run the commands below from repository root. The reader fetches the original workbook and checks its SHA-256 digest. The repository stores aggregate results, model weights and their training receipts. The prognostic comparison was retrospective. The linked event counts and the range over equally good matches are exploratory. [Registered analysis and amendments](PROTOCOL.md) · [Sources and field definitions](design.json) · [ALZ model settings](../patient_outcomes/formulation.json)

```sh
python -m pip install -r research/baseline_prognosis/requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B research/baseline_prognosis/clinical.py
python -B research/baseline_prognosis/patient_events.py
python -B research/baseline_prognosis/evaluate.py
python -B research/baseline_prognosis/compare_fits.py
python -B research/verify_formulation.py --check-pypi
```

To refit a single checkpoint, run `python -B research/baseline_prognosis/learn.py fit 0 primary 22` in an isolated checkout. The two folds, variants and seeds are listed in the training receipts.
