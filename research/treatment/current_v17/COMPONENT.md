# Can we predict whether a tau measurement will be readable?

**Predicting interference separately gave us 11 clear tau results in 20, up from nine.** The other nine were unclear. The starting rule also got 11. No new medicine emerged.

![In 20 picks the earlier model got nine clear tau results, the combined model 11 and the starting rule 11. Nine new picks stayed unclear.](../../../docs/test-components.svg)

## What happened to the compounds?

All 20 picks changed the [second tau measurement](https://pubchem.ncbi.nlm.nih.gov/bioassay/1460). For nine, the [interference check](https://pubchem.ncbi.nlm.nih.gov/bioassay/1463) was inconclusive. All clear results passed. Excluding unclear tests before ranking gives 18 passes in 20 from 645 compounds. We do not know in advance which measurements will be clear, so 18 cannot count as the model result. The two tau readings use the same experiment.

One compound from our earlier list, **INCA-6**, made the model’s selection. Its control was unclear. Of 15 matches to a phase 4 record or our earlier list, nifedipine and daunorubicin passed the follow-ups. Neither made the model’s 20. [Nifedipine has an exposure problem](RECHECK.md). Daunorubicin had about 33% survival in a [separate neuron screen](SURVIVAL.md) at 2 µM. None gives us grounds to expect better memory.

## Which change mattered?

We kept the [same lab experiments, sample IDs, chemical families and groups](RECHECK.md). This is a retrospective comparison with known results. We made three changes in sequence.

1. **Count every compound during training.** The earlier fit used resolved tests. Now only a documented complete result earns credit, even when we lack a clear reading. We still report unclear tests separately. With the same 16 inputs this gave 9 passes, compared with 9 earlier.
2. **Predict each requirement as well as the complete result.** A drug can produce a large signal and fail a control. We tried five simple models using first measurements, related screens, chemical structure and the [existing networks](RECHECK_FIT_PLAN.md). ParticleGAN learned mixtures of 16 predictions, including the lowest predicted chance of passing an individual test. This gave 11 complete passes. The nine unresolved checks matter. If the earlier choices turned out to be clear and successful where the new ones did not, our apparent gain could disappear.
3. **Change how ParticleGAN sees the examples.** We moved the origin to the mean example and used the largest absolute deviation as the scale. Proposal spread went from 0.073 to 0.079 against 0.097 for the examples. The average distance to the nearest example changed from 0.117 to 0.103. The 24 proposals produced 9.3 versus 10.4 distinct shortlists on average. Centering improved the training objective over the best starter in 4 of eight fits, compared with 3 before centering. It changed the held result from 11 to 11 passes. Neither this change nor the full model met the [rule for switching](COMPONENT_PLAN.md).

Averaging 24 starting examples in the version that used only four predictions from the full models gave 14 passes and six unclear readings. That comparison was one of many. It needs a different panel for a reliable estimate.

## What was the comparison?

From **972 compounds**, 115 passed the follow-ups, 530 failed and 327 had unclear results. These numbers describe follow-ups alone. Each rule chose five per group without using outcomes from the held families. A random list would contain 2.37 passes on average. The model got 9, 7 and 11 as we grew the training set from a quarter to half to all available families. The two seeds found 11 and 11 separately. With the largest family removed, the model found 11.

| Rule, 20 picks each | Pass | Unclear | Passing families | Picks shared with combined model | Gain for combined model, 95% range |
|---|---:|---:|---:|---:|---:|
| Earlier model | 9 | 9 | 9 | 5 | -5 to 8 |
| New labels, original inputs | 9 | 10 | 9 | 2 | -4 to 7 |
| First test, regression | 11 | 6 | 9 | 8 | -4 to 7 |
| Original random forest | 10 | 9 | 8 | 3 | -5 to 6 |
| Forest, one result | 12 | 7 | 10 | 7 | -6 to 4 |
| Forest, product of predictions | 11 | 9 | 10 | 9 | -4 to 6 |
| Forest, weakest test | 11 | 7 | 11 | 9 | -4 to 5 |
| Regression on 16 predictions | 10 | 9 | 8 | 6 | -5 to 5.025 |
| Best starting rule | 11 | 8 | 9 | 19 | -3 to 2 |
| **Combined model** | 11 | 9 | 9 | 20 | — |
| Centered inputs | 11 | 9 | 9 | 18 | -2 to 1 |
| Separate predictions only | 10 | 8 | 9 | 15 | -3 to 3 |
| Combined predictions only | 10 | 9 | 10 | 10 | -4 to 5 |
| Four full model predictions | 13 | 7 | 12 | 9 | -6 to 4 |
| Always use a new proposal | 12 | 8 | 12 | 15 | -4 to 3 |
| New random mixtures | 11 | 9 | 9 | 19 | -2 to 2 |
| Small changes to examples | 11 | 9 | 9 | 20 | -2 to 2 |
| Shuffled training answers | 4 | 10 | 4 | 0 | 1 to 13 |

A negative difference favors the comparison. Ranges use 10,000 paired resamples of chemical families within held groups, keeping scores fixed. They do not account for training variation or repeated exploration. The combined model found 2 more passes than the earlier model. The lower bound on that difference was -5. Shared unclear readings cancel when we calculate how far the choices could differ. In the least favorable resolution, the combined model trails by 3 passes. Agreement on clear comparisons between passing and failing compounds from different families was 90.4%.

<details><summary>Check the selections and reproduce the results</summary>

[Training plan](COMPONENT_PLAN.md) · [Predictions committed before grading](https://github.com/difflabai/alz-perturb-gan/blob/bc5d4767b7999c79a33df1da6b769f2fdd9f830b/research/treatment/current_v17/components/lock.json) · [Compound results](components/chosen.csv.gz) · [Drug matches](components/registered.csv) · [Every ranking](components/orders.csv.gz) · [Generated weights](components/weights.csv.gz) · [Diagnostics](components/diagnostics.csv) · [Decision](components/decision.json)

Use the environment from [the original retests](RECHECK_REPLAY.md). The updated search uses [ParticleGAN 0.19.0](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.19.0), Unified v21 with linear output, 64 starters, 24 retained examples and 24 proposals after 1,200 steps per seed. We ran 88 fits, with the original inputs, changes, deletions and negative control. Each supervised prediction used other groups for training. In the combined model the best starting rule stayed when a new proposal did not improve the training objective.

```sh
export PYTHONPATH=..:../trial_effects
python component_data.py --check
python component_fit.py --check
python component_eval.py --check
python component_chart.py --check
python -m unittest test_recheck test_component test_component_chart
```

Run from this directory with LUNG, BONE and NEURON set as in [the three-tissue study](THREE.md). For fresh training, pass --refit --check to the data and fit scripts. The conventional replay uses saved predictions and generated proposals.

</details>
