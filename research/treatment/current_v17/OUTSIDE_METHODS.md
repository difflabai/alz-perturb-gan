# How we tested the extra comparisons

[Patient results](OUTSIDE.md) · [Plan and candidate list](https://github.com/difflabai/alz-perturb-gan/commit/fadf8b6ecb38899a80b1f1c592f1f3e00716e5d4) · [Arm and visit choices](https://github.com/difflabai/alz-perturb-gan/commit/85d412943359c10c6938696619a471afb8f95773) · [Saved predictions](https://github.com/difflabai/alz-perturb-gan/commit/17187d88e2af8d4208c036d7f04cd5bb3798efe1)

## What did we know when we made the predictions?

This is a retrospective check on published trials. We used the [ClinicalTrials.gov data API](https://clinicaltrials.gov/data-api/about-api) and [stored the search](outside/search.json) on 21 December 2026. [Eligibility rules](OUTSIDE_PLAN.md) preceded downloading the result tables for this comparison. We saw results during manual review and knew some findings from earlier work. The [study decisions](outside/review.csv), [input values](outside/predictors.csv) and [forecasts](outside/forecasts.csv) were recorded before joining the [outcomes](outside/observations.csv) and grading them. This makes the calculation auditable. It cannot establish prospective performance.

* We sought completed comparisons outside our original panels. [Candidates](outside/candidates.csv) are filtered by registry language, available results, indexing and treatment headings. We can miss eligible studies. Each row of the [decision file](outside/review.csv) records why we used or omitted a trial. We selected one contrast and a joint visit. Outcome, analysis and row indices count from one. Arm indices count from zero. A negative analysis index reverses the reported estimate and interval. The scaling factors orient both measures so that positive favors the first arm.
* The model sees only [the first measurement](outside/query.csv) from each comparison after training. [The earlier studies](linked/pairs.csv) provide training pairs. We excluded training drugs that also appear in the contrast, keeping shared background treatment separate. The scope column names the excluded training labels. A scope of `all` keeps all training studies. There are **25 trials, 23 treatment contrasts and 2 training sets**. [Serious events](outside/events.csv) use their own denominators. [Study flow](outside/flow.csv) follows the periods, assignments and labels reported by each trial.
* Reversing the comparison cannot change the patient result. We supplied both directions of each training pair with equal weight per treatment, centered and scaled within the training set, then used half the difference of the forward and reversed predictions. The [primary run](outside_fit.py) uses the unmodified [ParticleGAN 0.19.1 release](RELEASE.md) with the [Alzheimer’s settings](../formulation.active.json). We added independent normal variation of 0.1 training standard deviations to both columns of sampled pairs and divided by the square root of 1.01. See [what happens without this change](LINKED.md).
* The [12 fits](outside/runs.csv) cover three methods and two seeds (22 and 251) per training set. We drew 4,096 synthetic pairs at each of 750, 1,500 and 3,000 steps. We gave more weight to pairs with a nearby first value, proportional to exp(−2 × squared distance) on the training scale. We averaged the two forecasts at 3,000 steps. We repeated without extra variation and with independently sampled first and second values. All methods use the same exclusions. We checked generator and prior parameters and reproduced [the draws](outside/runs.csv) from saved parameters. These draws add no trials or patients.
* We fixed a reader that inferred integers for whole-number limits in an otherwise numeric column. Retraining reproduced every generator checksum, sampled pair checksum and forecast from the earlier run.

## How to read the scores

The [primary score](outside/errors.csv) is mean absolute error in **percentage points of the scale range**, first averaged within each [treatment contrast](outside/by_group.csv), then across contrasts. We compare against no change, a straight line through zero, the same nearby-pair calculation on the original observations and a straight line fitted to generated pairs, plus using the cognitive difference directly. Lower error wins. Each difference is ParticleGAN error minus the listed method’s error. A negative number favors ParticleGAN. Direction compares signs of trial differences. A zero on either side gives no credit. See [the full estimates](outside/graded.csv).

We resampled whole treatment contrasts with replacement 10,000 times. The 95% intervals describe variation over this set and ignore measurement error within trials. The methods share training data and some comparisons share ingredients. We also [removed each contrast in turn](outside/omission.csv). We required at least five contrasts, at least 10% less error than the strongest simple method, a paired interval below zero, an advantage with either seed and every omission, and worse performance when breaking the training pairs. We show the subset inside the training range and, where possible, the subset between the smallest and largest observed absolute inputs. An input inside the range does not guarantee comparable patients.

## Which details changed the answer?

* **Two unusually large results.** [A care program](https://clinicaltrials.gov/study/NCT00120874?tab=results) compared two groups who both received memantine. Only ten and nine contributed to daily scores. In [one vaccine trial](https://clinicaltrials.gov/study/NCT00752232?tab=results), two people on ACC-001 and one receiving the matching adjuvant contributed daily scores at week 104. A 31.7-point advantage there shrank to 2.4 at week 78 (2 versus 5). Comparing those same two people with four receiving saline reversed the result to 15.4 points worse. [Removing the two studies](outside/influence.csv) left errors of 2.29 for ParticleGAN and 2.16 for no change.
* **Changed visits or scales.** We used the registry range for mild cognitive impairment scales and repeated without the two affected studies. In [the small bexarotene study](https://clinicaltrials.gov/study/NCT01782742?tab=results), the record describes independence in the opposite direction from the usual ADCS-ADL scale. We kept it out. The reported +4.563 points (−1.975 to 11.100) were uncertain. We computed [both interpretations](outside/other_predictions.csv) with the original fitted weights. The model failed to beat no difference either way. The [study report](https://pmc.ncbi.nlm.nih.gov/articles/PMC4731943/) found no clear overall clinical improvement.
* **Analysis choice.** The [BI 425809 study](https://clinicaltrials.gov/study/NCT02788513?tab=results) supplies a repeated-measures comparison of 2 mg with placebo (+0.05 points on ADAS-Cog). The arm means alone suggest −0.112. We kept the adjusted estimate. In the [levetiracetam crossover](https://jamanetwork.com/journals/jamaneurology/fullarticle/2784539) we used the paired estimate with lower ADAS-Cog better. Removing both comparisons still gave 4.35 versus 4.25 for no difference. In [TEAM-AD](https://pmc.ncbi.nlm.nih.gov/articles/PMC4109898/) we used the last scheduled visit. Excluding the study gave 4.12 versus 4.00.
* **Other comparisons.** Using the sign of the cognitive result alone gave 11 correct directions and two ties. Both training seeds missed by more than the strongest simple rule. At 750, 1,500 and 3,000 updates, model error was 3.93, 4.00 and 3.99. Training without added variation gave 3.99. The comparison with no difference changes little if the training pairs carry no information at all.
* **Counting people.** For AMBAR the pooled result in the paper differs from subtracting the rounded thinking means by 0.1. We cite the published pooled contrast and keep the first separate regimen for forecasting. Overall exits use randomized groups, serious events use safety groups and inferred percentage differences use Newcombe intervals based on Wilson limits. These descriptive checks and the extra analysis choices were added after viewing outcomes. None affects the primary forecast.

## Replay

Use Python 3.11 and the [release environment](RELEASE.md) from this directory. The following checks use the committed files without downloading study records.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=..:../trial_effects
python -B outside_search.py --check
python -B outside_fit.py --check
python -B outside_eval.py --check
python -B -m unittest test_outside
```

To retrain, set `WHEEL` to the release wheel and `MODELS` to a fresh scratch directory. This rebuilds and replays every fit before comparing the files.

```bash
python -B outside_fit.py "$MODELS" --wheel "$WHEEL" --index $(seq 0 11)
python -B outside_fit.py "$MODELS" --check
```

The raw API snapshot is separate. Use `DATA` for a local copy with query.json, headings.json and outcomes/ containing the [listed study files](outside/records.csv). The extraction checks reject changed records. Only when the registry still serves the pinned version, add `--refresh` to the first command and `--download` to the second to populate an empty cache. A new registry version needs a separate comparison. The committed tables preserve the selected measurements and permit offline scoring after a registry update.

```bash
python -B outside_search.py "$DATA" --check
python -B outside_fetch.py "$DATA" --check
python -B outside_design.py "$DATA" --check
python -B outside_join.py "$DATA" --check
python -B outside_patients.py "$DATA" --check
python -B outside_impact.py "$DATA" "$MODELS" --check
```
