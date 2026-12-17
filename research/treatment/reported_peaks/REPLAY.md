# How to check the results

We saved the [search plan](https://github.com/difflabai/alz-perturb-gan/commit/873d899d37f6056c35f2451e5a9d62c96f85ef52) before applying this screen and the [review rules and tables](https://github.com/difflabai/alz-perturb-gan/commit/924b209945426233f59690af8fab93356ac52d8e) after looking at possible matches and existing results. This is a retrospective check. The search was targeted. The number of groups above the threshold is not an estimate of how often a patient could reach it.

## What we counted

1. Start with the [missing results](../what_changes/gaps.csv). Reuse the [ClinicalTrials.gov search](../human_observations/REPLAY.md), snapshot 2026-12-16 10:00:05 UTC. Use the earlier match to the exact parent, molecular mass from ChEMBL 37, and [listed products](../extended/products.csv). The identity check on the research compound does not prove the contents of any product.
2. Use the stored [outcome labels](outcomes.csv.gz) and [numbers](groups.csv.gz) to reproduce the [automatic screen](screen.csv.gz). Count a result table once by trial ID and outcome position. Include the parent ID to count a match. Add class, category and arm for the observation. Positions start at one. The same peak can occur in multiple searches. In combination trials a table can also contain a completely different drug.
3. Check [every match flagged at the original low free fraction](audit.csv) against the source. This includes 9 drug, trial and outcome matches here. [Review decisions](review.csv) include some extra checks for lower results and single concentrations. Verify the compound, matrix, route, group, statistic and visit. Use the n for the visit when known. Otherwise we only have the reported group count. An eligibility age and an arm size cannot prove who contributed to every time point. [All reviewed rows](readings.csv) keep different measurements, special cases and exclusions. Only rows marked `group` enter the main comparison here.
4. Apply [protein binding estimates](binding.csv). Multiply ng/mL by the fraction free and divide by the parent's mass in g/mol to get µM. A free fraction with only an upper bound can’t support a definitive pair. This is a calculation from group summaries. We did not measure the free concentration. Variation in individuals, protein binding, the lab medium and time above an effective concentration remain unknown. See [material and metabolite checks](../active_forms/README.md).
5. Use the original quality filters at 24 hours. Choose the highest level within the estimate and the nearest level at most half as high. [All changes of pair](windows.csv.gz) include the lower limit and every observed concentration through the upper limit. A pair must exist throughout the range. A miss must hold on every selected pair. We keep the measured and ParticleGAN comparisons separate. They are two references for the same expression data. [Coverage](covered.csv.gz) includes the individual-well alternative with its own controls and thresholds.
6. Check the [individual plates](levels.csv) against the [earlier counts](../equal_repeats/levels.csv.gz). One plate can carry several levels. The count of plates at a level measures technical support. It adds no human participants or disease donors. A background growth warning is relevant even when a gene result fails.
7. For each of the [incomplete medicines](medicines.csv), check for an earlier pair in [source records](../what_changes/replay.py), [active parent studies](../active_parent/observed.csv) and [free observations](../human_observations/summary.csv). New means the first pair in this inventory supported at the lower end of the specified range in at least one eligible group. No extra credit for repeated visits, for peaks that span multiple concentrations, or for a result already possible in another record. This doesn't change the original all-study decision.
8. Check [528 pairs of lists](lists.csv.gz) from the [same 33 top tens](../../rounds/2026-12-15-products/picks.json). Cancel shared choices. Leave every incomplete or mixed case open in the differences. Then ask what would change if the new comparisons were accepted as misses. There are no new passes and no new fully settled differences. No model was trained or tuned here.

## How sensitive is this?

We tested half the lower free estimate, the total before binding, and [metformin hydrochloride mass](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=cce3253c-0d18-4c77-8b5c-79bafd5f9ed8) where applicable. The total is only a ceiling. The stored lower and upper 95% checks use reported confidence limits on the summary with the binding extremes, never a standard deviation, a coefficient of variation or a ratio interval. They are sensitivity checks, not confidence intervals for individual free concentrations.

After inspecting the main counts we added a more demanding check. Require at least ten reported contributors and two plates per level throughout the original binding range and at half the lower estimate. This was an exploratory choice. It is not a clinical threshold or a new test of significance. A visit can have fewer actual samples than the reported group size.

## Replay

Run these commands from this directory with Python 3.11 or newer. By default the scripts check the committed outputs. Use `--write` only to rebuild them. The app uses the same files.

```sh
sha256sum -c --quiet SHA256SUMS
python3 -B thresholds.py
python3 -B screen.py
python3 -B compare.py
python3 -B results.py
python3 -B -m unittest test_peaks
(cd ../../.. && python3 -B research/build.py --check)
```

Optional source verification requires the original local [registry snapshot](../human_observations/extended_queries.csv) and [ChEMBL SQLite release](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/). The first command verifies all archived response hashes and each result table before rebuilding the aggregate input in memory. A later query can change, even if the trial ID is the same.

```sh
python3 -B registry.py /path/to/outcomes
python3 -B thresholds.py --database /path/to/chembl_37.db
```

[Findings](README.md) · [Search design](PLAN.md) · [Aggregation](CRITERIA.md)
