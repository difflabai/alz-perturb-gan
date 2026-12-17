# Replay the comparison by fraction of peak

[Plan before matching](https://github.com/difflabai/alz-perturb-gan/blob/7d25062f758994d774b649a5669532bf0b41451e/research/treatment/blood_bands/PLAN.md) · [Locked predictions](https://github.com/difflabai/alz-perturb-gan/blob/c6c381fc9f74a74fbd230d7e8592291e63156b0c/research/treatment/blood_bands/lock.json) · [Later growth review](https://github.com/difflabai/alz-perturb-gan/blob/038727e57514c64e47895eaf8458b62bd94cd2e2/research/treatment/blood_bands/GROWTH.md) · [Results](README.md)

Use Python 3.11, NumPy 1.26.4, pandas 1.5.3 and the [existing environment](../repurpose/requirements.txt). No new training or remote data needed. Use the original committed files for the byte checks. In this directory run the following.

~~~sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
sha256sum -c --quiet SHA256SUMS
python3 -B cohort.py --check
python3 -B lock.py --check
python3 -B judge.py --check
python3 -B growth.py --check
python3 -B lookup.py --check
python3 -B -m unittest test_bands
~~~

## Reading the records

* [Observations](measurements.csv) and [panel](coverage.csv) keep the exact compounds, exposure and growth flags from [the identity audit](../plate_references/catalog.py) for every listed drug, including those absent from older model tables. No test concentration above 10 µM. Each included plate has at least four drug-free controls. The broader single-drug check includes readings with just one plate. All threshold checks depend on the measured lab endpoint. Tissue exposure and long-term safety remain unknown.
* [Pairs](pairs.csv.gz) use columns d1 and d2 for the two actual concentrations in µM, f1 and f2 for the fractions of the earlier lower blood estimate and s1, s2, t1, t2 for first and repeat plates. Unit IDs point to [the observation file](measurements.csv). Rows have zero-based indices. We prefer the first two eligible plates in hash order per drug. In a conflict we try the next ordered combination. A primary pair belongs to the new subset if no qualifying exact-concentration comparison was possible anywhere within both limits. The stable subgroup reapplies the cutoffs to fractions under both peak estimates. Swap 1 reverses first and second for the left drug, 2 for the right and 3 for both. We omit combinations that use a source plate as a target.
* [Predictions](predictions.csv.gz) and [repeat outcomes](outcomes.csv.gz) share row order. Score a correct sign as one, a tie as half. Average equally across partners for each drug then across drugs. The largest quarter rounds up and breaks ties by pair order. [Panels](panels.csv) show denominators including unavailable subsets. [Ranges](ranges.csv) use independent exponential multipliers within paired draws by whole family or target plate. Reuse one weight if two repeat readings share a plate. See [the original analysis](../close_calls/REPLAY.md) for the exact procedure and the frozen ParticleGAN 0.18.1 v17 rules. These are retrospective data. Uncertainty estimates are conditional on the measured sample, plate order and fixed model.
* The [solvent-only check](background.csv) uses the drug-free [wells](../individual_wells/solvent_wells.csv.gz) on the actual plates. Require the same position if the drug’s position stayed the same or different positions if it changed. Pick one pair uniformly per eligible drug unit and pair of plates in each draw, reusing that pair for all relevant comparisons. Match support, then reselect the strongest quarter. Compare with [1,000 draws](draws.csv.gz). Repeated technical conditions may affect both drugs and solvent controls. A difference is not a causal effect or a biological replicate.
* [Individual drugs](individual.csv) and [level counts](levels.csv) require two positives from the same cell variant at each level. The two-score repeat requires the direct and generated patterns on the same two plates. Distinct growth requires different nearby measurements for the two levels. We also record the separate direct and pattern results.
* The descriptive [growth review](growth_sources.csv) uses [the released panel rules](../growth_panels/REPLAY.md), [older PRISM check](../growth_panels/AMENDMENT.md) and [NCI protocols](https://dctd.cancer.gov/drug-discovery-development/assays/high-throughput-screening-services/nci60). A row tagged closest shows the nearest eligible growth concentration within a factor of two. Other rows show additional nearby warnings. Blank levels retain missing checks. A warning in any source removes the pair from the stricter analysis. A separate corroborating panel must be outside PRISM. Cell counts and viability readouts are imperfect proxies for tissue function.
* [Selected comparisons](selected.csv) give the highest quarter for the primary and new subsets separately. Rows can recur when selected in both. [Growth sensitivity](warnings.csv) repeats selection inside each filtered subset, keeping the original drug levels. [Deletion check](deletions.csv) omits one drug at a time. [Lookup](lookup.csv) includes each distinct pair once. The new and identical-concentration comparisons answer different questions. No unmeasured value was imputed.
