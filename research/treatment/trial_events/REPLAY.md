# Checking the event comparisons

We published [the question](https://github.com/difflabai/alz-perturb-gan/commit/134b8017b678b247f4584738ae2b221b4209c3b6) and [the arm list and event dictionary](https://github.com/difflabai/alz-perturb-gan/commit/410f4493a09ac99f419d3ee94c7c50c83760d99c) before downloading the numerical reports for this screen. This is a retrospective reuse of publicly reported studies. Earlier reports were known. The displayed examples and the comparison with the older event file are exploratory.

## What is in the numbers?

We used [ClinicalTrials.gov](https://clinicaltrials.gov/) data downloaded on 17 December 2026, release 2026-12-17T10:00:07. We filtered registry results, assigned arms, standardized names and calculated differences. The study sponsors or investigators submitted the original results. See the [registry definitions](https://clinicaltrials.gov/policy/results-definitions#Result_AdverseEvents) and [terms](https://clinicaltrials.gov/about-site/terms-conditions). These reports can change. Each result includes the original trial link.

* Of 40,836 registry records 536 met the [arm rules](LABELS.md) for this project. Of these, 509 had usable totals for serious adverse events. 27 had missing counts, zero denominators or more people in the groups than in the actual enrollment. Retain each reason in [results.csv](results.csv). For 168 of the 509, the registry event field lacked a time window. The longer-window filter in [compare.py](compare.py) is deliberately strict and can miss long studies described in prose.
* There were 111 medicines with a serious event comparison and 24 with at least one selected term. For the 183 with incomplete lab evidence the corresponding figures were 104 (479 trials) and 22 (28 trials). Trial counts refer to separate registrations. No pooling of people, periods or event categories. Multiple terms may apply to one person. A person can also be included in several trials.
* We used participants affected divided by participants at risk from the same field on both sides. For a drug proportion p and placebo proportion q, the estimate is 100 × (p − q). Calculate separate 95% Wilson intervals. Subtract the hypotenuse formed by the lower error in p and upper error in q. Add the hypotenuse formed by the upper error in p and lower error in q. Scale both limits by 100. These are [Newcombe intervals](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.confint_proportions_2indep.html) for separate groups. We also checked all 1,883 distinct contrasts across the three projects against statsmodels, with agreement to 0.000001 percentage point.
* This calculation treats groups as independent and uses the posted safety populations. It makes no adjustment for unequal exposure, incomplete follow-up, event recurrence, competing risks, group randomization, multiple comparisons or selection for reporting. The original safety population can differ from the randomized population. The number without a listed event is not an estimate of safety. The registry may omit other events below a reporting threshold. An event called serious and an event called severe need not use the same definition.
* For [the comparison with the previous search](coverage_check.py), keep only paired rows with the same event dictionary, one per medicine when counting coverage. Preserve older records in the union even when they would miss today’s arm rule. The earlier table focused on serious events, used a different size filter and allowed other designs. The gain describes access to a comparison in either source. It cannot be attributed to one change in the method.
* An earlier clinical measure means at least one previous comparison in the [direct column after recovery](../hidden_measures/medicines.csv) (`after` greater than zero). The endpoint can be a biomarker or a test in another population. The names of conditions in [cohort.csv](cohort.csv) are text matches, not confirmed diagnoses. Keep the earlier clinical and lab decisions unchanged. The first ParticleGAN lists are the union of the original ParticleGAN and ParticleGAN 750 selections. No new model was trained and no patient outcome was predicted.

## Replay with the files here

Python 3.11, standard library only. Run in this folder.

```sh
sha256sum -c --quiet INPUT.sha256
sha256sum -c --quiet SHA256SUMS
python3 -B compare.py --check
python3 -B coverage_check.py --check
python3 -B -m unittest test_events
```

The [arm list](cohort.csv) and [counts](counts.csv) are the compact inputs for this replay. [Source hashes](source.csv) cover canonical uncompressed trial JSON. [Page hashes](pages.csv) cover the earlier label pages.

## Check against the registry snapshot

The live API changes. Use an existing cache for the same release. The collectors use the public [API](https://clinicaltrials.gov/data-api/api). An exact replay requires that release and the original 400-record label pages. For a later release make a new snapshot, review the exclusions again and freeze a new list before retrieving outcomes.

```sh
# Omit the two collection lines when using an existing cache.
python3 -B collect_labels.py /path/to/cache/raw
python3 -B match_arms.py /path/to/cache/raw --check
python3 -B collect_counts.py /path/to/cache/counts
python3 -B compare.py /path/to/cache/counts --check
```

The three projects used the same cache. A single call to the count collector accepts all three cohort files as additional positional arguments to avoid retrieving the same trial more than once. The source page hashes include pagination tokens. A later request may return different tokens.
