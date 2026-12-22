# Checking the contribution of the molecule

22 December 2026 · [What we found](MOLECULE_FORECAST.md) · [Prespecified comparison](https://github.com/difflabai/alz-perturb-gan/blob/ba402e214dca118c862a95a41fda152aa8250b3f/research/treatment/current_v17/MOLECULE_FORECAST_PLAN.md) · [Saved forecasts](https://github.com/difflabai/alz-perturb-gan/blob/6c86adda620d3ea307e39e453b254b1938dac18b/research/treatment/current_v17/molecule_forecast/forecasts.csv)

## What was measured?

We paired a thinking test with a measure of daily activity at the designated visit in each [trial](linked/pairs.csv). We divided by each scale’s range and multiplied by 100. Positive means better on the study drug. The pairing includes both group levels and changes from baseline. A common range does not make the tasks or populations equivalent. A point here is not a percentage of people retaining independence.

Of 41 comparisons across 32 drugs we could score 26 comparisons of 20 drugs in 17 families. The [other 15 comparisons](molecule_forecast/unmatched.csv) include antibodies outside this model. Each of the four training sets included 15 drugs. The families held out in each test shared no drug with the training set. The galantamine comparison uses [separate evidence](MATCHED_EVIDENCE_METHODS.md).

## What worked?

Mean absolute error in daily skills points per 100, giving each drug equal weight. Lower is better.

| Inputs and method | Error |
|---|---:|
| Expect no difference | 1.667 |
| Thinking alone, straight line | 1.726 |
| Use the thinking difference unchanged | 2.362 |
| Average of similar measured trials by thinking | 1.715 |
| Thinking alone, ParticleGAN | 1.675 |
| Add CellGemma with generated tissue | 1.646 |
| Add CellGemma with measured tissue | 1.674 |
| Add CellGemma with compressed tissue | 1.651 |
| Rotate the scores among training drugs | 1.716 |

The main model beat zero for 12 of 20 drugs. Across all 20, it reduced error by 0.020 points (95% family resampling range −0.201 to +0.138 for model minus zero). It improved on ParticleGAN with thinking alone by 1.7% (difference −0.029, range −0.218 to +0.140). Measured tissue won on one seed, generated tissue on the other. The combined model passed just one of 14 required checks. It beat the rule that copied the thinking test gap directly to daily skills. Removing the molecular score still beat that rule substantially.

Average error changed from 1.666 at initialization to 1.665 at 750 steps, 1.578 at 1,500 and 1.646 at 3,000. The two final runs gave 1.647 and 1.664. Signed error averaged +1.010, overestimating benefit. Halving the number of training drugs raised error to 1.946. In 2 of 26 comparisons an input exceeded its training range. Added training noise gave 1.630 with the drug score and 1.710 without it. Fitting a line to generated examples with the score gave 1.701.

**Check the study analysis before interpreting a miss.** The [VALAD registry](https://clinicaltrials.gov/study/NCT03282916?tab=results) gives 52.4 and 54.3 out of 78 at week 78. The [paper](https://pubmed.ncbi.nlm.nih.gov/41405855/) reports an adjusted difference in change of −3.62 on the original scale (95% interval −8.16 to +0.93). In the largest miss, [valproate](https://clinicaltrials.gov/study/NCT00071721?tab=results), the raw 24-month difference was −7.56 on our scale and the prediction was −0.15. The [trial analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC7003728/) found no clear slowing of decline and reported toxicity. Excluding that drug leaves a mean miss of 1.343 for the model versus 1.356 for zero. This last check is exploratory.

## How we linked the two models

The [input panel](molecule_forecast/queries.csv) contains 26 comparisons of 20 drugs in 17 families. Previous publications, clinical results and earlier errors were known. We committed the analysis plan, kept all studies of each drug family out of its fit and saved all predictions before scoring. This is a retrospective check. An omitted family during scoring uses the same trained models. Folds share training data.

1. **Ask for a drug response.** Use [the original tissue profiles](RELEASE.md), reproduced with ParticleGAN 0.19.1 and the Unified v21 settings. We used the existing two-position scores from Google’s [CellGemma](https://huggingface.co/google/cellgemma-e4b) at 1 µM, with equal weight for gene increases and decreases. See the [input check](SECOND_GENE.md). These nominal inputs tell us nothing about dose in patients. The score could reflect an adaptive response, drug recognition or noise. Previous knowledge in a pretrained model cannot be excluded.
2. **Learn the relationship to patient results.** Use [ParticleGAN 0.19.1](https://pypi.org/project/particlegan/0.19.1/) with the [Alzheimer’s Unified v17 settings](../formulation.active.json) for each new fit. Learn a joint distribution of the clinical measurement, the molecular score and the outcome, with one total vote per drug. For comparison remove the molecular coordinate. Fit preprocessing inside each training group. Center scores using the mean across training drugs. Include each training example and its sign reversal with equal weights. The held family’s outcome never enters the fit. The model sees no names or family labels in this step.
3. **Make a forecast.** Draw 4,096 examples per run and average the nearby outcomes at the observed inputs. Reverse the inputs and subtract that forecast from the original, then divide by two. Average the two seeds. Generated examples do not increase the number of drugs or trial participants. Repeat with a line fitted to the generated examples. Also fit simple rules directly on the observed training data. Rotation assigns the next training drug’s score in sorted order while leaving held inputs unchanged.
4. **Check the claim.** Average absolute error across comparisons within drug, then equally across drugs. Require at least 10% lower average error than each required control, better results with each seed, better results after dropping any one family from scoring and a negative upper limit for the difference over 10,000 resamples of whole families. This last range describes variability in this sample. See [every contrast](molecule_forecast/comparisons.csv) and [the final decision](molecule_forecast/evaluation.json).

[Training groups](molecule_forecast/training.csv) · [72 runs](molecule_forecast/runs.csv) · [All predictions by seed](molecule_forecast/individual.csv) · [Learning curves and bias](molecule_forecast/scores.csv) · [Drug errors](molecule_forecast/by_drug.csv) · [Gaps](molecule_forecast/gaps.csv) · [Remove a family](molecule_forecast/removals.csv) · [Coverage](molecule_forecast/support.csv) · [Spread and correlations](molecule_forecast/covariance.csv)

## Replay

Start in this directory using Python 3.11, the same dependencies and the verified wheel from the [release instructions](RELEASE.md). Set WHEEL to the published wheel path. The default prediction command replays the saved states without training. Run the final two commands only for a new fit, setting MODELS to an empty directory outside this checkout.

```sh
export PYTHONPATH=..:../trial_effects PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B molecule_data.py --check
python -B molecule_predict.py --wheel "$WHEEL"
python -B molecule_eval.py --check
python -B -m unittest test_molecule_forecast

python -B molecule_fit.py --wheel "$WHEEL" --root "$MODELS" --fit $(seq 0 71)
python -B molecule_predict.py --wheel "$WHEEL" --root "$MODELS"
```
