# Reproduce the measurement counts

16 December 2026. These are retrospective tests of [the original question](https://github.com/difflabai/alz-perturb-gan/blob/7e23e3a1dfd2e5ad34485980d8ceabb52ff0c5b7/research/treatment/missing_levels/PLAN.md) and [a recorded follow-up](https://github.com/difflabai/alz-perturb-gan/blob/af2d40a1770eeb58a48d89e58d744a2217711627/research/treatment/missing_levels/FOLLOW_UP.md). We saw the original outcomes and the seven changes in pair selection before planning the second part. We did not retrain a model or change any earlier score.

## Local replay

Run with Python 3.11 or newer and the repository files in this directory.

```sh
set -e
python3 -B measurements.py
python3 -B windows.py --check
python3 -B cost.py --check
python3 -B menu.py --check
python3 -B schedule_pairs.py --check
python3 -B test_missing.py
sha256sum --check SHA256SUMS
python3 -B ../../build.py --check
python3 -B ../../test_charts.py
```

Omit `--check` on the analysis commands to recreate local outputs. To compare all projects from scratch, use the same revision of this analysis in the three repositories. Run `schedule_pairs.py --local-only` in each, then set LUNG, BONE and NEURON to the absolute COPD, osteoporosis and Alzheimer’s repository paths and run `python3 -B schedule_pairs.py --refresh --check` in each. The supplied cross-project table supports single-repository replay. One row is a different medicine and cell assay. Only the concentrations are shared.

## Data and units

* The [current decisions](../available_peaks/current.csv) determine the cohort. We excluded 2 uncertain forms, including all their measurements. We additionally excluded a wells result at any concentration with an unresolved contributing identity. Counts match the [identity review](../available_peaks/REPLAY.md). There are 408 published and 412 well-based readings across the retained drugs, including completed comparisons.
* One level means one distinct 24-hour concentration in micromoles per litre (µM) in the NPC neural progenitor model. Readings can use multiple plates. No plate, generated sample or optimization step adds a biological donor. A selected lab concentration is neither a dose for a person nor a validated tissue exposure.
* We reproduced [the earlier published windows](../media_limits/limits.csv) and the passing pairs for the original gene check in [the earlier any-pair search](../common_levels/any_pair.csv). We kept the direct disease pattern and [the separate ParticleGAN 0.18.1 reconstruction](../extended/README.md) distinct. A match at a concentration means the score exceeds the [cutoff for its view](../individual_wells/cutoffs.csv), using the respective direct or separate score. Identical expression data underlie the two scores. Requiring both gives a sensitivity check. The second score cannot confirm the first independently.
* Read the [individual wells analysis](../individual_wells/REPLAY.md) before comparing the versions. We kept its separate thresholds. The repeat check requires a favorable average and every plate above threshold, with at least two plates at each level. The solvent check requires at least four controls per plate. The published plate count says how many passed quality checks. We cannot use that count to infer agreement.
* [Active sources](../media_limits/sources.csv) provide conditional free blood peak intervals. Where there is only a total, the possible free interval starts at zero. No minimum is reported without a positive lower bound. The test assumes the numeric lab and blood concentrations are comparable. Binding, route, duration, tissue distribution and toxicity can invalidate that assumption. Other source estimates are used only for sensitivity. A smaller half-peak is a stress test, not a new claim about exposure.

## How to read the files

1. [windows.csv](windows.csv) has one row per medicine per view. `rule` permits any upper limit. `any` also permits any skipped levels. `through_total` extends the allowed limit through total blood concentration or leaves the limit unconstrained if there are no sources. `observed` checks the original selection rule over active ranges. `any_within_max` allows skipping within the largest recorded upper limit, even above a lower estimate. [sensitivity.csv](sensitivity.csv) retains every pair passing at least one gene view, including solvent checks. The strict lab count also requires distinct growth measurements, plate checks and the smoking or external bone pattern where available. It does not by itself impose a blood limit.
2. [minimum.csv](minimum.csv) assumes extra readings could all be favorable. `some` prices any completed pair. `direct`, `particle` and `joint` require the respective gene scores. `plates`, `sensitivity`, `growth` and `robust` add the indicated conditions on retained readings to the joint check. Growth here uses the original check per level. It does not exclude warnings from other screens or guarantee two distinct growth readings. This is a lower bound on **concentrations**, not a count of plates, people or feasible experiments.
3. By default the pair must be identical across all active estimates. `_variable` lets the pair change while requiring success at every supported limit. `_lower` uses only the smallest limit. `_no_cap` permits hypothetical additions beyond 10 µM, within the same blood estimate. This says nothing about observations outside the archive. `blocked` means impossible under the stated rule. It does not rule out a redesigned assay.
4. [gaps.csv](gaps.csv) condenses that calculation. [methods.csv](methods.csv) retains the [original top tens](../../rounds/2026-12-15-products/picks.json). Counts overlap between lists. [planned.csv](planned.csv) checks the actual proposals, including those with later warnings. A missing gene measurement is never recorded as passing.
5. [options.csv](options.csv) lists all candidate growth pairs before exclusions, using the [prior panel rules](../growth_panels/PLAN.md). [same_pair.csv](same_pair.csv) distinguishes the best pair under the active estimates from the more conservative comparison. There are 43 possible plans before the later checks and holds. Four screens supply pairs. We require adequate cell counts in the relevant screen, both growth measures for NCI, and both the nominal and recorded levels inside the lower limit. We reject a new level within a factor of 1.1 of an earlier gene measurement, and warnings up to twofold away. We check all alternative limits separately. We keep previously flagged parent, growth and trial concerns on hold.
6. After examining the menu we also checked nearby [Sanger warnings](../growth_transfer/README.md) under both control choices and excluded pairs with an intervening gene miss in either summary. These are exploratory restrictions. That leaves 282 possible pairs for 25 medicines. [comparisons.csv](comparisons.csv) keeps the previous pair where possible, then prefers more screens, lower upper concentration and higher lower concentration. A second two-screen option is shown when available. A lack of nearby warnings may reflect missing data. No cell result establishes safety, repair or clinical benefit.

## Checking the arithmetic

Between measured levels the selection rule is constant. At a fixed limit, adding only a lower level helps only if the retained higher one passes and there is room for a new lower one. A new higher level can retain a favorable lower level x only while it is at least twice x and below twice the next measured level. If nothing works, a new higher level and half of it can win unless the top position is fixed. We verify each cost independently at exact breakpoints and midpoints using rational arithmetic. The tests exhaust 2,187 small grids with different thresholds and favorable subsets.

If a measured level enters at a higher estimate, the top position must change. We also ask whether both pairs might pass. A failed reading exactly at a supported limit cannot be displaced there. For the single intervening miss between separate studies, the code verifies an explicit three-level solution. Unrecognized more complex cases stop for review. Output precision follows the published numeric records and does not establish experimental precision.
