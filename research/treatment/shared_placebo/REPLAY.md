# How we counted each group once

We posted [the question](https://github.com/difflabai/alz-perturb-gan/commit/87d388d6228b7a43b060be1f889b80c32e15d567) and [the arms and amounts](https://github.com/difflabai/alz-perturb-gan/commit/5fa05b166912a4e99a7f4bd6bca86af628f7f6b9) before collecting the numbers for this screen. Some studies had appeared in previous searches. This is a retrospective study of coverage. The examples were chosen before this download. They are not independent tests of a forecast.

The source was [ClinicalTrials.gov](https://clinicaltrials.gov/), release 2026-12-17T10:00:07, downloaded 17 December 2026. We matched names, assigned amounts, checked the denominators and calculated differences. The original trial teams provided the results. See [definitions](https://clinicaltrials.gov/policy/results-definitions#Result_AdverseEvents), [terms of use](https://clinicaltrials.gov/about-site/terms-conditions) and the [earlier study](../trial_events/REPLAY.md). The registry may have changed since collection.

## Counting

1. [Assignment](assign.py) uses the same adult, diagnosis label and drug dictionaries as before. The [label restrictions](LABELS.md) limit the search to a common set of active groups and a single placebo arm. The mass on the label does not capture absorption, active metabolites, changes during treatment or the amount that reached the target tissue. Related products or extensions can be mistaken for the same exposure. The [exclusions](review.csv) supplement the [automatic audit](audit.csv).
2. Of 40 selected studies, 39 had usable totals for serious events. Among medicines with missing data 38 trials had those totals for 26 medicines. Count a medicine once even if it appears in many studies. In the [coverage table](coverage.csv), prior total means the two-group search. Prior terms includes the earlier registry pairs with the same dictionary. Searched terms uses the dose comparison alone. The [medicine file](medicines.csv) retains the [prior list definitions](../trial_events/REPLAY.md).
3. Each trial, event type, event index and group gives one [observation](counts.csv). Use the registration's affected and at-risk totals for serious events overall and deaths. Each individual event term uses its own affected and at-risk numbers. No sums of people across terms. A trial with two active arms A and B and a placebo C contributes A minus C, B minus C and B minus A. The direct comparison uses neither C nor two independent placebo groups. For more amounts, compare each against placebo and the highest against the lowest.
4. The [analysis](contrast.py) reports absolute differences in percentage points with 95% Newcombe intervals from Wilson limits. The final two interval columns use the Bonferroni rule with error probability 0.05 divided by the number of comparisons for that outcome in that trial. It does not require independence between comparisons. These are approximate intervals for independent participants in each arm. They ignore variation in exposure and follow-up, selective reporting, other endpoints and the many other studies considered. No correction attempts to turn this search into a confirmatory finding.
5. The three projects used 118 distinct registrations, including 115 with usable overall serious-event totals for 68 drugs. The [missing data](results.csv) retain their reasons. Across projects we checked the 605 distinct usable contrasts and both sets of limits against [statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.confint_proportions_2indep.html) to within 0.000001 percentage point. One study can appear in several projects. No drug passed a lab or clinical check through this procedure.

## Replay

Use Python 3.11 from this directory. No third-party libraries are needed for the replay.

```sh
sha256sum -c --quiet INPUT.sha256
sha256sum -c --quiet SHA256SUMS
python3 -B contrast.py --check
python3 -B -m unittest test_doses
```

To verify source extraction against the dated label pages and numerical responses, use the [previous collectors](../trial_events/REPLAY.md) with the arm file from this directory. Omit the two collection steps if the dated files are already available. Never mix registry releases. Revisit the label review and freeze a new list when updating.

```sh
python3 -B ../trial_events/collect_labels.py /path/to/cache/raw
python3 -B assign.py /path/to/cache/raw --check
python3 -B ../trial_events/collect_counts.py /path/to/cache/many arms.csv
python3 -B contrast.py /path/to/cache/many --check
```

The three projects shared one registry cache. For the joint download we passed the three arm files to the collector together. See the [canonical JSON hashes](sources.csv). The [trial on daily activities in Alzheimer’s](../nilotinib/README.md) is separate from the Parkinson’s trial.
