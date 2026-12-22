# How we checked why people left

[Drug results](COMPLETION.md) · [All comparisons and errors](COMPLETION_NUMBERS.md) · [Original plan](COMPLETION_PLAN.md) · [Dated selection](https://github.com/difflabai/alz-perturb-gan/commit/58109e3c051e577c7ae99fc50983142f769db7f7)

**What was fixed?** We reused the [original lists and ranks](completion/lists.csv) before scoring the panel. The design is retrospective. Some counts and outcomes were already known. The earlier model screens used their recorded versions. All new fits and inference here use [ParticleGAN 0.19.1](RELEASE.md) and the [ALZ unified_v17 settings](../formulation.active.json). The exit check never reorders drugs.

Keep [four places among 39 drugs](FULL_DECODER.md) using the original longer CellGemma answers. The treatment comparisons here use semagacestat 100 mg and lanabecestat 20 mg. Higher-dose findings stay separate. A favorable result on an everyday activity scale in a secondary analysis carries less weight than an independently confirmed primary endpoint.

The counts include [trial closure](https://clinicaltrials.gov/study/NCT00679627?tab=results) among departures for any reason. Separate that from people leaving because of adverse events. The semagacestat [initial treatment periods](completion/review.csv) have no explicit duration in the serious-event field. Even the narrower analysis therefore has imperfect timing information.

## Who counts?

1. Match each [registered comparison](completion/sources.csv) to the [first applicable randomized period and group IDs](completion/review.csv). Confirm the starters and the arithmetic of recorded exits. Exclude unmatched arms, run-ins and later extensions. Safety analyses can use a different set of people. A starter in the flow record may never have received a dose.
2. Count people whose [reason for leaving](completion/reasons.csv) was an adverse event. Accept an explicitly nonfatal or clinical adverse-event category. Keep death, laboratory results, lack of efficacy, stopping doses and sponsor decisions separate. Silence stays missing unless the registry says everyone completed. Other reasons can prevent someone being observed long enough to leave for an adverse event.
3. For each treatment group divide this count by its own number starting that period. Subtract the comparison proportion and multiply by 100. Use unadjusted 95% Newcombe intervals from independent Wilson limits. These intervals describe sampling uncertainty, without adjustment for multiple comparisons, missing data or differing follow-up. They cannot show who benefited and also experienced harm.
4. Recover a missing result only from a [named figure or table](completion/external.csv) with the same comparison. Keep the registry record intact. The [combined index](completion/review_queue.csv) displays the observed counts, paired source and earlier review inputs for each study. Its first group is the original comparison direction. The [pick table](completion/picks.csv) reverses sign and interval endpoints when the picked drug is second.

## How we flag a result

Our earlier review flagged one extra death, two extra people with serious events per 100, or a specific concern recorded in advance of this exercise. It is a prompt from this project. Anyone can see the reason in the index. Missing counts are listed. Absence of a flag cannot establish safety.

Here we flag **two or more additional exits per 100** for attention and report one and five as sensitivity checks. We chose two to highlight a difference of one person in 50. It is a research threshold. A pick must have passed its earlier outcome rule and have an upper limit below the threshold to count as meeting both checks. A failed outcome or lower limit at or above that threshold counts as a miss. Other cases are unresolved. Earlier concerns stay visible.

## What ParticleGAN could see

We asked whether an available serious-event summary could recover a missing exit result. Both numbers come from the same trial and can involve the same people. The model has no information about an untested drug, its mechanism or a particular patient. This task tests whether a missing field can be estimated after treatment.

* Start with the [daily-outcome panel](everyday/harms.csv). Use [pairs](completion/pairs.csv) with both registry measures and an identified parent. Use the serious-event difference per 100 as the only input and the exit difference per 100 as the target. The [other trial comparisons](comparators/results.csv) do not train the model.
* Withhold entire drug groups. Sort the group IDs by SHA-256, hold out every fourth ID starting at each offset in turn, and repeat with half the remaining groups rounded up. Keep the same test groups. Give each training group equal weight, then each trial within it. Include each comparison in both directions at half weight. Fit scales only in training.
* Use two seeds (22 and 251) for each of three settings in four splits at two training sizes. These 48 fits all use 64 particles and batches of 64. The main setting adds independent noise with standard deviation 0.1 to each standardized coordinate, then restores the scale. Compare with no noise and with independent draws of the two coordinates to break the pairing. Check [all runs](completion/runs.csv) at 750, 1,500 and 3,000 updates.
* At each checkpoint draw 4,096 pairs. Estimate the exit difference by weighting nearby generated pairs with a Gaussian kernel of width 0.5 in standardized input units. Average the forward estimate and the negative of the reversed one. Average seeds, bound the difference to ±100 and score at 3,000 updates. The alternatives include the same method on measured trials, a line through zero, a line on generated pairs, copying the input and predicting zero.
* Weight each withheld drug group equally when averaging absolute error. Misses and false calls count trials. Resample groups 10,000 times with predictions fixed. The [rule for further testing](COMPLETION_PLAN.md) requires at least five groups, a 10% error reduction over the strongest comparison, a difference interval below zero, gains across seeds and group omissions, worse results on broken pairs and no additional misses or false calls.
* The narrower analysis scores only rows marked in [the review](completion/review.csv) as more comparable in follow-up. Some records still have incomplete timing or different group sizes. After reviewing the results we [checked equal group sizes separately](completion/group_sizes.csv), keeping the estimates fixed. Equal totals alone cannot establish matching people. The [supplementary test](COMPLETION_ADDITIONS.md) uses the same saved generators, withholding the whole drug or averaging the four full splits for an absent drug. The additional published outcomes were already known.

## Replay

From this directory use Python 3.11 and [these dependencies](../requirements.txt). Check the input hashes, regenerate the tables and reproduce the full-training predictions from the [24 saved generators](completion/models) without network access.

~~~sh
set -e
unset MKL_CBWR
export PYTHONPATH=..:../trial_effects
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B completion_audit.py --check
python -B completion_fit.py --check
python -B completion_eval.py --check
python -B completion_tables.py --check
python -B completion_replay.py --check
python -B -m unittest test_completion
~~~

To check the original registry extraction, supply a directory of archived JSON outside the checkout or download matching versions. The download stops if a trial has been revised. The [source manifest](completion/sources.json) records the requested fields and date. The saved counts and decisions above remain available offline.

~~~sh
FLOW=$(mktemp -d)
python -B completion_source.py "$FLOW" --download --check
python -B completion_data.py "$FLOW" --check
~~~

To retrain all generators including the half-size runs, use the published wheel. The checks compare weights, draws, scores and all 144 checkpoint records. Exact reproduction depends on the numerical environment.

~~~sh
CACHE=$(mktemp -d)
python -m pip download --no-deps --only-binary=:all: --dest "$CACHE" particlegan==0.19.1
WHEEL="$CACHE/particlegan-0.19.1-py3-none-any.whl"
python -B completion_fit.py "$CACHE" --wheel "$WHEEL" --index $(seq 0 47)
python -B completion_fit.py "$CACHE" --check
python -B completion_transfer.py "$CACHE" --check
~~~
