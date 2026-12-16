# Reproduce the trial comparison

[Results](README.md) · [Search plan](https://github.com/difflabai/alz-perturb-gan/tree/92ebf2e3dd5bf6178b32e730428a901d9c129c57/research/treatment/paired_trials) · [Frozen candidates](https://github.com/difflabai/alz-perturb-gan/tree/74c07d466ea697300035a0e2519651e851a2b253/research/treatment/paired_trials) · [Outcome choices before extraction](https://github.com/difflabai/alz-perturb-gan/tree/aacffcab08edab8a9de2da8fd6d283bab879431f/research/treatment/paired_trials)

## What we counted

* ClinicalTrials.gov snapshot **16 December 2026 at 10:00:05**, one day after the [parallel search](../other_trials/REPLAY.md). We used the original randomized interventional filter and excluded the parallel label. Of 7,958 results-reported studies, 5,526 were crossover, 899 single group, 745 factorial, 736 sequential and 52 had no model label. No overlapping trial IDs with the earlier parallel index. We checked the label against the actual treatment groups. Always check the source before interpreting a study. [Registry API](https://clinicaltrials.gov/data-api/api) · [Terms](https://clinicaltrials.gov/terms-conditions)
* The [trial index](index.csv.gz) retains 351 trials with no eligible adult age flag. We restricted matches to the 7,607 with an adult or older age flag and kept mixed ages visible. The [frozen file](frozen.csv) contains **71 links** among 44 medicines and 55 trials with a possible outcome. The old-title flag marks any match using earlier patterns in that trial. The additional names of tests and target-condition primary outcomes yielded 2 counted links in studies with no earlier title hit. The earlier flag does not imply that a trial was already counted.
* [Protocol labels](arms.csv) and [matching titles](outcomes.csv) preceded the [design review](design.csv). We chose one relevant endpoint per drug and study before reading its numbers. Of 42 links retained for results review, 31 had a matched numeric comparison across 28 trials (21 crossover). We checked actual result labels, designs and eligibility before recording [group IDs and exceptions](groups.csv). These final group choices are a manual review after download. We saw earlier studies and results. Nothing here is a prospective model test.
* A match needs two groups with positive denominators and numeric measurements in the same outcome class and category. Review [pairs.csv](pairs.csv) for the exact assignments. The active arm comes first in each pair. We keep multiple doses and subgroups, including repeated controls. For treatment sequences, modeled dose curves, ambiguous mixtures and missing values we record the reason for withholding a comparison. With multiple reported times we retain all rows, including any baseline. We did not select a favorable time. Unresolved primary choices were not replaced with secondary results.
* Coverage counts distinct medicines with at least one match. [Current outcomes](../parent_levels/current.csv) define the population with missing lab data. The earlier count combines the initial and additional single-ingredient study IDs in the [parallel ledger](../other_trials/medicines.csv). We exclude safety term matches, ambiguous follow-up studies and links counted only from papers. [Plans](../active_parent/plans.csv) include both the original and retained blood checks. The 33 lists overlap. We do not count their duplicate medicines as independent evidence.
* [Raw hashes](records.csv) identify the canonical JSON responses for eligibility and results. See the compressed CSVs for [endpoint definitions](profile.csv.gz), [outcome group descriptions](labels.csv.gz), [measurements](values.csv.gz), [posted analyses](analyses.csv.gz), [participant flow](flow.csv.gz) and [adverse events](safety.csv.gz). Join measurements and analyses on trial and one-based outcome position, then check group IDs and class labels. IDs starting with OG, FG and EG belong to different tables. Never equate these groups by number. Follow-up and analysis populations may differ. Missing data are unknown.

## How we handled uncertainty

Use within-person analyses when available. Avoid treating two periods as independent groups. Coverage is weaker than a valid effect estimate. For example, patients can drop out after one treatment or still be affected by it in the next period. In a multi-arm trial check the exact formulation and route. In a factorial trial hold the other assignment fixed. Inspect a common background, period and test before attributing change. [Cochrane guidance](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-23)

The [sensitivity file](uncertainty.csv) illustrates why simply subtracting averages is inadequate. If n complete pairs have per-person standard deviations s and u and unknown correlation r, a paired difference has standard error sqrt(((s − u)² + 2su(1 − r))/n). We used t quantiles with n − 1 degrees of freedom. We show −1, 0, 0.5, 0.9 and 1 to include the mathematical extremes. These conditional 95% ranges assume complete participant summaries without order or carryover effects. No correlation was fitted or chosen. If reported dispersions refer to individual repeated ratings or blocks, these hypothetical ranges need not apply. They are not a substitute for the published analysis.

The [metformin paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5476214/) used a linear mixed model accounting for period, sequence and participant. For the medication term with one numerator degree of freedom, the squared t statistic equals F. We inferred the magnitude of t from each rounded two-sided p value and the denominator degrees of freedom reported in tables 2 and 3. We verified agreement with the rounded F statistic to 0.01. We used the magnitude of the coefficient divided by that t value for the standard error and the same degrees of freedom for the approximate 95% interval. These intervals were reconstructed by us. They are exploratory, uncorrected for other tests and too short to measure slowing decline. For the fluid calculation, plasma and CSF in ng/mL divided by 129.16 g/mol give µM on the parent basis. The publication reports SDs of 828.0 and 71.0 ng/mL respectively. We did not replace the free blood estimate with these fasting measurements.

## Commands

Use Python and the existing [requirements](../requirements.txt) from this directory. These checks use committed files and need no network.

```sh
sha256sum -c --quiet SHA256SUMS
python3 coverage_lists.py
python3 uncertainty.py
python3 -m unittest test_trials
```

To rescan from the original snapshot, set CACHE to its directory and run the following. Later registry versions fail closed. The public files support the comparison and coverage checks even after a registry revision.

```sh
python3 screen.py "$CACHE"
python3 summaries.py "$CACHE"
```

For a new wave, use a fresh directory, check the new registry date, review the plan and update the date, size and trial ID digest. Fetch protocols with `python3 catalogue.py "$CACHE"` and group titles with `python3 catalogue.py "$CACHE" --labels`. Run the screen with `--write`. Save the new choices before fetching numerical results with `python3 postings.py "$CACHE"`. Review actual groups and population before regenerating the comparison files. Each stage checks rather than rewrites stored results unless passed `--write`.
