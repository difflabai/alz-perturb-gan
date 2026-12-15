# Audit the comparison

**15 December 2026.** This is a retrospective analysis. We had already seen the lab measurements and several blood studies. We pinned the [rules](https://github.com/difflabai/alz-perturb-gan/commit/1e339a64eb2422a9c8d39c656573e95dbabd621e) and [exposure inputs](https://github.com/difflabai/alz-perturb-gan/tree/55fa8a3d6144d6103fa109e8e13d9e948a81ce76/research/treatment/bounds) separately. No model or threshold was refit. The [earlier published rows](../extended/current.csv) remain unchanged.

## Local verification

Python 3.11 and the committed files are sufficient for this check. Run here.

```sh
python3 -B resolve.py --check
python3 -B opportunities.py --check
python3 -B test_bounds.py
python3 -B ../../build.py --check
python3 -B ../../test_charts.py
```

[decisions.csv](decisions.csv) records old and new results, the active reference and the first peak admitting any comparison or a passing pair. The latter is a minimum, not a continuous interval. Larger peaks may select a different, failing pair. [ranges.csv](ranges.csv) retains each pair selected in each reference interval. The row number refers to the respective original source worksheet, except for clinical reviews where it refers to [clinical.csv](clinical.csv) including the header. Active means the source was used for the decision. A blank count of levels in range means there is no single applicable estimate. Where there are several studies, the outer endpoints summarize them. Only individual study intervals are evaluated, never the gaps between them.

[opportunities.csv](opportunities.csv) covers unresolved drugs with one numerical peak. First count the minimum new positive gene measurements needed to make a qualifying pair, ignoring any cost of new growth measurements. At fixed peak, new levels can change the chosen pair only when they cross the existing concentrations or their halves or doubles. The test checks every boundary and the interior of every interval. The old observation must already have adequate growth if it is part of this hypothetical pair.

Then restrict additions to the [separate PRISM panel](anchors.csv). Keep the nominal and actual tested levels in range, retain the 80% growth requirement and the COPD A549 check, require separate anchors for both readings and keep new levels more than a factor of 1.10 away from existing ones. Recalculate the original pair after each hypothetical addition. Minimize new gene measurements, breaking ties by higher levels first. A blank means no such plan on this grid. These are coverage calculations. They are not drug doses or forecasts of gene changes.

## Rebuild the additional inputs

Use the three project directories in [the previous replay](../extended/REPLAY.md), with Python 3.11, [the same versions](../repurpose/requirements.txt) and pyarrow. Set LUNG, BONE, NEURON and TARGETS in the environment. BINDING points to the original Sutherland files and CACHE to the original pooled expression and growth cache. Place the following source files in EXTRAS. [evidence.py](evidence.py) verifies the hashes.

- [Sutherland et al.](https://doi.org/10.1038/s41467-023-40064-9) from BINDING. [identity.csv](identity.csv) retests only entries the earlier screen excluded as ambiguous. Exact standardized structures distinguish the different forms, subject to the limitations of the original structure annotation.
- [Liston and Davis, Supplementary Table 1](https://doi.org/10.1158/1078-0432.22466502.v1), [download](https://ndownloader.figshare.com/files/39917886) as oncology.xlsx. [products.csv](products.csv) contains derived values, the original row and exclusions. Source under [CC BY](https://creativecommons.org/licenses/by/4.0/). We require total concentration and reported mass to agree to 1% after conversion. For a range of protein binding fractions, multiply the total peak by one minus each bound in reverse order. Include the boundaries conservatively. A named product supplies evidence for one formulation and population. It cannot resolve tissue exposure or tolerability.
- [PDX-008 clinical overview](https://www.pmda.go.jp/drugs/2017/P20170605001/770098000_22900AMX00585000_G100_1.pdf#page=25) as G100.pdf and [clinical pharmacology](https://www.pmda.go.jp/drugs/2017/P20170605001/770098000_22900AMX00585000_K100_1.pdf#page=88) as K100.pdf. The combined mean is transcribed, with the binding assumption on PDF page 42 of K100. G100 pages 27–28 give the individual forms. No independent patient count is added. [Earlier clinical inputs](https://github.com/difflabai/osteoporosis-perturb-gan/blob/81283705e859ebf5c4a05d4df14c3600961c4ab9/research/treatment/coverage/human.csv) use the same parent mass and provide the other human references.
- [Smit et al.](https://doi.org/10.1021/acs.chemrestox.0c00294.s002), [download](https://ndownloader.figshare.com/files/25871579) as tx0c00294_si_002.zip. File 07 contains 905 peak records and 681 ordinary therapeutic records. [pooled.csv](pooled.csv) counts the source types for the drugs with missing peaks. We excluded pooled medians from current decisions.

```sh
export LUNG BONE NEURON TARGETS
python -B evidence.py "$EXTRAS" "$BINDING" --check
python -B opportunities.py --input "$CACHE/growth.csv.gz" --check
```

To regenerate, run the same commands without the check flag in a clean worktree. Run evidence.py, resolve.py, opportunities.py and ../../build.py in that order. The report builder derives [current.csv](current.csv) from the previous decisions and the new audit. Tests also check that the historical snapshot survives.
