# Reproduce the blood comparison

This is a retrospective addition to the [measurement plan](../common_levels/README.md). The earlier files reproduce the earlier decisions. [Current results](current.csv) reflect the added sources. All concentrations here are for interpreting archival studies, with no dosing recommendation.

## What we found across the three projects

| Starting from 161 comparisons missing blood data | Comparisons |
|---|---:|
| Two lab readings now usable, gene change too small | 6 |
| All lab readings above the reviewed estimates | 21 |
| At most one gene reading covered | 9 |
| Need the free fraction to tell whether we have a pair | 3 |
| No new usable estimate or limit | 122 |

The six came from the targeted study and label search. **The trial registry alone did not resolve any pair.** We could establish that even the largest total we found was below the lowest lab reading for 13 of the 21. Eight others required binding information. Some upper bounds use a range that starts at zero. An upper bound is useful for ruling out coverage at that exposure. It cannot establish how little or how much drug reached tissue.

The 104 medicines were missing a usable blood estimate for at least one of the three conditions. For 71, at least one project had two measurements far enough apart. That represents 101 of 161 comparisons. A medicine can occur more than once, without adding independent patients, samples, trials or model runs.

## Sources

1. [Complete roster](roster.csv) · [Study counts and checksums](counts.csv) · [All returned study IDs](matches.csv). We queried each name across all indications on [ClinicalTrials.gov](https://clinicaltrials.gov/) using the [API](https://clinicaltrials.gov/data-api/api) snapshot dated 15 December 2026 at 10:00:05. We retrieved 1,036 intervention and record matches from 970 distinct records. No disease filter. This search used the listed names. Synonyms and spelling variants may be missed. This is a processed extract. Check the individual result links for corrections and the [terms of use](https://clinicaltrials.gov/about-site/terms-conditions).
2. [Registry screening](registry.py) flagged 532 outcome fields reporting a peak-like title and concentration unit. We reviewed the 53 containing the ingredient in the outcome text. [Decisions](reviewed.csv) give 26 included fields in 23 trials and the exclusions. The [53 group measurements](registry.csv) come from nine medicines. An outcome can report multiple treatments, days and metabolites. The source ID gives the trial, one-based outcome index, one-based class and exact registry arm. For example, [NCT03642873](https://clinicaltrials.gov/study/NCT03642873?tab=results) reports guaifenesin and hydrocodone side by side. We count only the guaifenesin values. Counts are per result. Never add crossover periods.
3. [Other human measurements](literature.csv) give 53 summaries for 18 more ingredients. These were selected by hand. This is not an exhaustive systematic review. Group sizes come from the source, with blanks where unclear. We label the highest observed group value, a reported extreme and a summary of individual maxima separately. In the tryptophan study we used measured free values and total concentrations at the same times. Baseline and combined nutrition matter. In the azelaic acid review we used the **baseline-corrected** values. For [doxapram](https://pubmed.ncbi.nlm.nih.gov/3360049/), the final value was highest. We included the two human bolus summaries cited in the [discussion of a separate study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9031635/). No animal value enters this analysis. [Additional exclusions](excluded.csv) include a different salt with only a quantification limit and whole-blood fingolimod results. We did not assume that a whole-blood and a plasma level are interchangeable.
4. [Binding sources and structures](binding.csv) include the human plasma sheet in the [Krumpholz dataset](https://doi.org/10.1093/database/baae063). [Row-level checks](plasma.csv) show which structures match in full. Reject incomplete stereochemistry. Use the envelope, including published label limits. Examples include brexpiprazole at 0 to 1.5% free and doxapram at 37.6 to 44%. Differences in assay conditions limit precision. For daunorubicin and trimethobenzamide we did not find a reliable fraction that would settle the comparisons. [Serum results for daunorubicin](https://pubmed.ncbi.nlm.nih.gov/7324172/) conflict with [other binding work](https://pubmed.ncbi.nlm.nih.gov/8823501/). We never use doxorubicin as a substitute.
5. [Thresholds by study](thresholds.csv) show every local match including the product route, example listing and full parent ID. Multiply a concentration in µg/mL by 1,000 or a concentration in pg/mL by 0.001 before dividing by the parent mass in g/mol. Convert nM to µM by dividing by 1,000. Divide the first lab level or the first possible upper member of a pair by that total. A required fraction over 1 cannot be met at that total. A blank pair threshold means the lab data cannot supply a pair at any exposure. For a paired reading to be in range across every trimethobenzamide summary, about 0.297% would need to be free for the first lung or bone pair. The Alzheimer’s search has only one reading. We do not assume a free fraction for this drug.
6. [Windows](windows.csv) give every decision boundary per source, over the continuous range, under a half-to-double sensitivity analysis and with repeat samples. The row from the preceding boundary applies up to the next measurement. Examine the [actual gene scores and growth values](../extended/concentrations.csv.gz) and [ParticleGAN profile scores](../extended/signals.csv.gz) separately. The clinical measurements changed which pair to read. They did not train the models. A total limit that admits two readings can include both a possible miss and no coverage. That stays unassessed.
7. [All shared choices](all_choices.csv) combine the earlier choices with [new options](new_plans.csv). The count of references in this table refers to original reference sources. We treated the new range as one envelope across all included study arms. We reran the [same search](../common_levels/schedule.py) for a minimal shared set, the [same early stopping rule](../first_result/first.py) and the [same repeat check](../quality/repeat.py). We held the measured drug response and study thresholds fixed. No one obtained a new gene measurement by interpolation. Cell growth in the archive is a separate cancer-cell test. It cannot establish tolerability.

## Replay

With Python 3.11, start in this directory. No network, new model run or third-party package is required for the local replay.

```sh
sha256sum -c SHA256SUMS
python3 -B exposure.py --check
python3 -B follow.py --check
python3 -B -m unittest test_exposure
python3 -B ../../build.py --check
python3 -B ../../test_charts.py
```

For an independent check of identities use RDKit. To replay the supplementary sheet, provide `suppl_data/Krumpholz_et_al_fu_dataset_post_review.xlsx` from the supplement to `plasma.py` with openpyxl installed. For the original PRISM archive see [the extraction notes](../bounds/REPLAY.md).

```sh
python3 -B exposure.py --chemistry --check
python3 -B plasma.py "$WORKBOOK" --check
python3 -B follow.py --archive "$GROWTH" --check
```

To recheck all three sources of new plans, use the three repository folders in `LUNG`, `BONE` and `NEURON`, then run `python3 -B follow.py --combine --check`. Rebuild the local plan in each first with `--local` when updating data. The committed copies of [input checksums](SHA256SUMS) fix the source files.

```sh
python3 -B fetch.py "$CACHE"
python3 -B registry.py "$CACHE" --check
```

The last two commands require the matching live snapshot. To check an existing frozen cache offline, run just the registry checker. The public registry changes. The registry checker rejects stale or inconsistent versions. Use a new folder and repeat the manual review before accepting a different release. The saved study IDs, table positions, summaries and checksums are sufficient to audit the analysis locally even when older raw results are unavailable.
