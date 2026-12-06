# Can community exercise trials predict falls during dementia rehabilitation?

Among 179 FINALEX participants with a baseline Neuropsychiatric Inventory, the exercise groups recorded 1.48 falls per person-year against 2.87 with usual care. The adjusted rate ratio was 0.48 (95% CI 0.39–0.60). Spouses kept daily diaries. Across the full trial of 210 home-dwelling people with Alzheimer’s disease and a spousal caregiver, the mean 12-month Functional Independence Measure change was −7.1 points for home exercise, −10.3 for group exercise and −14.4 for usual care. All three groups lost function. Tailored, twice-weekly supervised exercise over one year deserves further study for preserving independence in this setting. [FINALEX primary trial](https://pubmed.ncbi.nlm.nih.gov/23589097/) · [Pooled fall rates in the secondary analysis](https://doi.org/10.1111/jgs.15614)

PrAISED randomized 365 people with early dementia or mild cognitive impairment living at home. Median exposure was 31 therapy sessions over one year. Only 128 participants supplied every calendar for the prespecified months 4–15 falls analysis. The exercise and control groups recorded 79 and 200 falls, with published annual rates of 1.49 and 2.47. The adjusted rate ratio of 0.78 (95% CI 0.46–1.31) leaves benefit uncertain. The primary daily-function difference was −1.3 points (95% CI −5.2 to 2.6). Serious adverse events occurred in 38 intervention and 22 control participants. Investigators judged none treatment-related. Differences in supervision, population and diary completion prevent attributing the difference between trials to dose. [PrAISED randomized trial](https://doi.org/10.1136/bmj-2023-074787)

Both comparator rates exceeded the 2.40 upper limit in training. The model gave both exercise groups the same forecast of 1.30 and flagged fewer falls in both. This saturation and the uncertainty around PrAISED's measured effect limit the forecast's value for choosing whom to treat.

## Fall rates per person-year

| Trial and comparator input | Comparator | Model | Prediction band | Observed exercise rate | In training range |
|---|---:|---:|---:|---:|:---:|
| FINALEX, NPI subset | 2.87 | 1.30 | 0.73–2.35 | 1.48 | No |
| PrAISED | 2.47 | 1.30 | 0.73–2.35 | 1.49 | No |

## How well did the model transfer?

Eleven community trials supplied training data, six separate trials calibrated the interval and four tested performance. The source review contributed 30 trials before exclusions. The disease trials above were kept out of all three groups. The three project reports share the same community benchmark. No participant-level prediction was attempted. [Selection by trial](selection.csv) · [Study protocol and source](PROTOCOL.md)

Mean absolute log error gives equal weight to each trial. Smaller values indicate closer forecasts. On the four reserved community trials, ridge regression averaged an absolute error of 0.063 falls per person-year and covered all four observed rates. The primary model averaged 0.161 and covered three. Its only community coverage miss was close to the reporting precision. Lipsitz’s published 0.46 falls per person-year lies just below the lower bound of 0.4615. The underlying unrounded rate could be inside the band. The primary model’s interval excluded the comparator twice, both times outside the training input range (0.69–2.40). The two ALZ variants produced identical predictions for each seed at the evaluated inputs. Each training condition contained a single arm-rate pair. Repetition and model draws add no independent trials.

| Method | Community error | Disease error | Disease rates inside band |
|---|---:|---:|---:|
| ALZ primary | 0.230 | 0.130 | 2/2 |
| ALZ challenger | 0.230 | 0.130 | 2/2 |
| Carry control forward | 0.490 | 0.584 | 0/2 |
| Mean log rate ratio | 0.414 | 0.336 | 2/2 |
| Median active rate | 0.391 | 0.535 | 0/2 |
| Ridge regression | 0.091 | 0.114 | 2/2 |

The primary model failed the prespecified requirement to beat every simple baseline on both sets. The interval targets 80% marginal coverage for exchangeable new trials. A disease-specific program with a different active comparator, delivery schedule or case mix can have a different error distribution. For care decisions, the trial's measured treatment contrast and its uncertainty carry more weight than a forecast of a single arm. [All predictions](scored.csv) · [Mean errors, interval widths and coverage](comparison.csv) · [Model decision](decision.json)

## Reproduction

Use the reference Python 3.11 research environment. The formulation checker verifies the PyPI release and wheel hash. The repository replay regenerates the published files from committed weights. To train from scratch in a separate checkout, run the four fits before replaying. The source extraction is optional and requires pdfplumber. The input PDF's SHA-256 is checked before reading the two pages. The checkout already includes the extracted rates. [Numerical source table](source.csv) · [Extraction script](extract.py)

```sh
python -m pip install -r research/patient_outcomes/requirements.txt
python research/verify_formulation.py --check-pypi
python research/falls/prepare.py
for variant in primary challenger; do
  for seed in 22 251; do
    python research/falls/model.py fit "$variant" "$seed"
  done
done
python research/falls/model.py freeze
python research/falls/bands.py
python research/falls/score.py
```
