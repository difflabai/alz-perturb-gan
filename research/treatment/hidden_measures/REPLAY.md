# Check the recovered trial comparisons

**We searched for measures the headings missed.** A whole questionnaire may have a published score for one symptom. A trial in which people switch treatments may still show how the two randomized groups did before anyone switched.

The [first plan](https://github.com/difflabai/alz-perturb-gan/tree/4421d2a2bebfde10ba4be4e8c616e5f89986ff80/research/treatment/hidden_measures), [label review rules](https://github.com/difflabai/alz-perturb-gan/tree/3f279e371997eb1c8e7c1d78185d48ea8a941a82/research/treatment/hidden_measures) and [chosen pairs](https://github.com/difflabai/alz-perturb-gan/tree/e92d2b099158454ab4d914d811fd681cef30893c/research/treatment/hidden_measures) record when decisions were made. This is a retrospective search. Some earlier outcomes, papers and free text were known before we downloaded the structured results. The intervals cover selected examples reviewed after extraction. We made no multiple testing adjustment and use no thresholds to call a treatment effective.

## Audit without network access

Use Python 3.11 or later and SciPy for the confidence intervals. Run in this directory. All steps below check the saved results. None rewrites them.

```sh
sha256sum -c --quiet SHA256SUMS
python3 -B archive.py
python3 -B contrast.py
python3 -B compare.py
python3 -B intervals.py
python3 -B -m unittest test_tables
python3 -B ../../build.py --check
```

1. [Frozen treatment pairs](frozen.csv) use one-based outcome and group positions within each record. The digest is for the label set. [archive.py](archive.py) checks it against the selected results in [the compressed archive](aggregate.json.gz). The archive covers reviewed entries with public group data. It excludes unrelated outcome results and participant-level data. [Records](records.csv.gz) include source hashes. [Flow](flow.csv.gz), [safety](safety.csv.gz), [group pairs](pairs.csv.gz), [values](values.csv.gz) and [trial analyses](analyses.csv.gz) remain separate.
2. [contrast.py](contrast.py) compares the same outcome, class and category in the two selected arms. See [all pairs and exclusions](row_pairs.csv.gz). A total for the outcome table can exceed the number assessed at a visit. We retain more specific denominators from rows or unambiguous labels, flag conflicts, and keep the source of each number. Posted zero is different from missing. “Better” indicates the orientation of a scale. It does not assess credibility, significance or clinical benefit. A target flag is a search match and still requires review of diagnosis, treatment, exposure and timing.
3. [compare.py](compare.py) selects one result per drug and trial. It prioritizes direct results over narrower ones, then primary, secondary, other prespecified and post hoc outcomes. It uses trial order for ties, preferring a last common visit where identifiable. It keeps [all medicines](medicines.csv), including those with no result. A trial listed in earlier work can add a measure without adding a comparison. A medicine counts once per project. The same people can contribute to several records. Never sum their counts.
4. [intervals.py](intervals.py) uses the difference of reported means with Welch intervals for independent groups or the randomized first period, and differences in percentages with Newcombe intervals from Wilson limits for counts. A published adjusted interval takes precedence where specified. We do not infer paired precision from separate group summaries. Baseline imbalance, losses, repeated testing, differing estimates and inconsistent denominators can matter more than random error. The examples do not imply a rank across drugs.

## Source inventory

The [ClinicalTrials.gov API](https://clinicaltrials.gov/data-api/api) release of 16 December 2026 at 10:00:05 UTC contained **48,786** randomized interventional studies with results. We used [the registry terms](https://clinicaltrials.gov/about-site/terms-conditions). Credit for the trial data belongs to the respective contributors. The registry does not endorse this interpretation.

The previous title searches covered 40,812 parallel studies and 7,958 of other designs. We kept the older results. The current release added 16 studies and changed four existing records. [Directory](directory.csv.gz), [medicine matches](drugs.csv.gz) and [outcome labels](outcomes.csv.gz) track the added pass. [Screen](screen.csv.gz), [treatment groups](designs.csv.gz), [table labels](nested.csv.gz), [manual review](review.csv) and [all decisions](decisions.csv.gz) preserve inclusions and exclusions. Matching names, definitions, group labels and units can still miss things. [Read the exceptions](DECISIONS.md).

The full raw search cache is separate from the compact replay above. With the original cache in `$TRIALS`, run these additional checks.

```sh
python3 -B directory.py "$TRIALS" --check
python3 -B scan.py "$TRIALS"
python3 -B triage.py "$TRIALS" --prepare
python3 -B freeze.py "$TRIALS/selected"
python3 -B archive.py "$TRIALS"
```

[Directory download](directory.py) requests labels without measurement values. [Result download](download.py) requests summaries only after the pairs are selected. Both use one release. A later API response needs a separate dated review, including new names, groups, labels and hashes. Do not overwrite the original. [The earlier searches](../paired_trials/REPLAY.md) describe the comparison lists and record history.
