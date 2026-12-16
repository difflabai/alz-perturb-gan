# Reproduce the comparison

We filed the [blood-limit question](https://github.com/difflabai/alz-perturb-gan/blob/33df3bf0b39a32d29c00afb2cd92612bbdcc0c8a/research/treatment/what_changes/PLAN.md) and a [ranking follow-up](https://github.com/difflabai/alz-perturb-gan/blob/d0d445387fcc8768015d9b4e8f8c310f977a1ce3/research/treatment/what_changes/RANK_PLAN.md) during an exploratory analysis on 16 December 2026. We knew the results of the original 33 lists, the earlier dose scan and the small differences in the top tens. We kept the published picks and decisions unchanged.

From this folder, use the [original environment](../repurpose/requirements.txt). The checks here require NumPy, SciPy and scikit-learn. They use the saved predictions. There is no new training.

```bash
sha256sum -c --quiet SHA256SUMS
for task in replay limits focus settle ranking
do
    python3 -B "$task.py" || exit 1
done
python3 -B -m unittest test_changes
```

Use `--write` to regenerate a table before deliberately updating a result. The default compares every output to the committed version, after decompression for gzip. The [original model replay](../repurpose/REPLAY.md) covers ParticleGAN 0.18.1 with the Alzheimer’s Unified v17 formulation and the earlier CellGemma inputs. Run [the report builder](../../PROTOCOL.md) from the project root to refresh the website.

## Measurements

[replay.py](replay.py) reads the [same identity and level rules](../missing_levels/measurements.py). We independently verified [408 profile levels and 412 sample averages](inputs.csv) against both gene score files and the laboratory plate records. These are drug–level combinations across all verified medicines. They span 79 and 80 plates respectively. 1 and 1 combinations rely on just one plate. Reanalyzing the same well or changing the reference does not add an independent observation.

For published profiles the gene score must exceed 0.052280. For the original sample averages the direct threshold is 0.050000. 73 of 1286 solvent controls exceeded the latter. Use the full precision thresholds in [inputs.csv](inputs.csv), including the separate ParticleGAN reference. The controls may share plates. These counts are not patient false-positive rates.

A new blood limit can only change a selection when it crosses a measured level. For each higher level, take the highest measured partner no greater than half that amount. The interval starts at the higher level, inclusively, and ends just before the next measured level. A blank upper end means no upper boundary. We compared these intervals with a brute-force enumeration, the previous [all-level table](../missing_levels/windows.csv) and every current [selected pair](../parent_levels/pairs.csv). [All intervals](intervals.csv.gz) include both views and the input estimates they intersect. An upper limit without a positive lower estimate is recorded separately. Overlap does not establish exposure. These pair rules do not require a smooth concentration response.

* [All drugs](all.csv) and [incomplete drugs](gaps.csv) keep records with uncertain identity separate. An exclusion means the archive includes an eligible pair, and every pair selected under that rule misses the gene target or warns on growth. An unknown growth result cannot make a gene miss pass. A gene match with unknown growth stays open.
* A repeated miss requires two plates for at least one failing gene score, averaged in the main calculation. The stricter check requires two plates for both levels of every pair and no shared growth reading. Distinct plates need not mean independent donors. The strongest check also requires the original and individual-sample views to rule out a pass under both reference patterns and under any eligible pair for the direct score. For each selected pair of sample averages at least one level must miss on every plate before and after solvent adjustment with four or more controls on each plate.
* [Possible intervals](possible.csv) include missing growth. The columns for the exact same levels differ from the best result at any limit. Repeats and solvent-adjusted scores are separate. A blank check means unavailable. Growth measured in cancer cells is a warning screen only. [Prior exposure cautions](../source_check/README.md) and [conflicting growth tests](../growth_panels/README.md) remain in force.

## Unknown outcomes and measurements

[limits.py](limits.py) first rebuilds all 66 previous comparisons. [Summary](summary.csv) covers all 528 unique pairs and each run against 32 other methods. If each list has L or R unique unresolved medicines and every observed result missed, the difference can range from −R to L. The worst case for determining the exact difference requires resolving all L + R. A strict lead for the left is possible with R + 1 favorable resolutions if L is positive. For example, one left-only hit and R right-only misses suffice. No favorable results are assumed to exist.

We first hold prior misses fixed. We separately allow all of them to change and include the mixed case when present. In the strict blood-only calculation a success requires an existing pair meeting both checks. The sample-agreement variant also requires the same two levels to be selectable at the same limit and to clear growth in the second view. These are logical bounds on the fixed archive. They do not come from a population model.

[focus.py](focus.py) considers every subset of the [proposed experiments](options.csv) at each budget. A comparison is touched when some tested drug belongs to exactly one side. It is covered when the tested set contains all outstanding differences. We maximize reach, then complete coverage, then the number of strictly documented pairs and the total number of disagreements touched, breaking ties alphabetically. We report distinct lists separately. Only the two final 1,200-step runs count as ParticleGAN references. The optional subset with no excluded pairs filters the available tests, leaving the rest of the original unknowns intact.

[settle.py](settle.py) also considers new measurements without reusable growth data. It keeps only cases where the [earlier minimum](../parent_levels/gaps.csv) allows two new levels in both views. This assumes favorable hypothetical measurements, with repeats and all growth, identity, exposure and secondary checks. It does not prove that any two specific levels work across studies. We compare every union of complete unresolved differences up to ten medicines. Dropping a drug that contributes to no complete difference cannot reduce coverage. At equal coverage we minimize drug count, then prefer existing growth plans. A drug in two cell types still needs two experiments.

## Complete data

[ranking.py](ranking.py) verifies the 16-weight score calculations and both regressions on held-out families using saved development scores. It reproduces the original ten picks, observed hits and average precision for each method. For each list size, it checks whether one common binary result per drug could make both runs beat every control by two. Each list’s advantage over a control is the sum of hit indicators unique to the list minus the sum unique to the control. We reject impossible margins by overlap, check obvious feasible assignments and otherwise solve those linear inequalities for binary outcomes. These artificial assignments test the design only. No hypothetical label enters the [measured counts](budgets.csv.gz).

We use the original stable sort for the list cutoffs. Full-ranking average precision adds precision weighted by the increase in recall at each distinct score. Concordance counts ties as a half. We resample chemical families as units, with replacement, using seed 12152026 and 5,000 draws. Both methods see the same sampled families. The strongest of 27 controls is selected again per metric per draw. The weaker of the two final runs is recalculated too. Missing scores for undefined metrics are counted in the output. The reported ranges are percentile summaries conditional on the fitted models. Different list sizes overlap and the comparison methods are related. No new independent validation occurred.

[Ranking differences by size](swaps.csv.gz) · [Gene scores](../repurpose/assays.csv) · [Original scores](../repurpose/rankings.csv) · [Unit and regression tests](test_changes.py)
