# What the data can settle

The [plan](PLAN.md) was committed before this analysis, after earlier work had already revealed some of the measurements. This is an exploratory review. It leaves every [earlier classification](../clinical_levels/current.csv) intact.

## Reading the files

- [Each open case](review.csv) has a single gap label. `needs_new_levels` asks whether even an unlimited blood ceiling would fail to yield two measurements separated by at least a factor of two. Across the three projects, 304 of 717 are in that position. Of the 161 with no usable blood estimate, 60 also lack a pair. In the other 101 an estimate could settle a comparison. **None of the 161 passed both tests for any possible ceiling.** A negative here concerns this screen only.
- [Same levels](shared.csv) uses the same parent ID, full structure key, 24 hours and nominal levels. Start with the highest shared level at or below the smallest reviewed peak, then the highest shared level at or below half the first. The lab score targets stay specific to each project. A field ending in `same_pair` checks whether the original pair at the low end of the range is identical. A blank result means there was no common pair. The [input pins](sources.csv) name the three exact commits. Results overlap across rows.
- [All gene-positive pairs](any_pair.csv) deliberately ignores the selection order and searches for any two qualifying levels. Of 227 pairs, only 27 were within the highest estimates. Only three also had two distinct growth readings above the cutoff. One was azacitidine in the bone search under one study. The others skipped intervening misses, four for belinostat in the lung search and two for hydroxyurea in the bone search. This retrospective selection cannot validate a drug.
- ParticleGAN 0.18.1 supplies the separate frozen disease patterns from [the original comparison](../repurpose/README.md). We repeat the gene check on the same drug measurements. Neither a second score nor another model seed increases the number of donors. See [lower-level prediction](../levels/README.md) for held-out results. We filled no missing value with a prediction.

| Projects | Shared medicines | One or more identical levels | Pair before blood limit | Pair in range |
|---|---:|---:|---:|---:|
| COPD and osteoporosis | 291 | 236 | 170 | 77 |
| COPD and Alzheimer’s | 160 | 138 | 19 | 7 |
| Osteoporosis and Alzheimer’s | 103 | 60 | 19 | 7 |
| All three | 96 | 52 | 19 | 7 |

## What about time or protein binding?

The [time archive](times.csv) adds 1,195 records outside 24 hours across all three lists. We examined each time separately. In Alzheimer’s, [50 open cases](other_times.csv) had other times, none with a pair at a common time below the lowest applicable peak. Across all three projects there were 15 with a usable single level at another time. Mixing times would change the question.

Our primary comparison uses nominal lab levels and estimated unbound blood peaks. Some drug may bind in a well. In the [sensitivity check](sensitivity.csv) we multiplied both gene test concentrations by the same hypothetical available fraction. We left the original growth measurements alone. For 556 open comparisons with a blood estimate, the count with a definite gene miss over the full interval changed as follows.

| Fraction available in the well | COPD | Osteoporosis | Alzheimer’s |
|---|---:|---:|---:|
| 100% | 0 | 0 | 0 |
| 75% | 8 | 4 | 0 |
| 50% | 16 | 18 | 0 |
| 25% | 42 | 36 | 3 |
| 10% | 59 | 53 | 8 |

**No robust positive.** Midostaurin in the lung search could meet both checks in part of the estimated range only if at most about 25% of the nominal drug was available. Different assumptions give a miss or too few levels. We have no measurement of that fraction in those wells. The `fraction_*` fields give the largest fraction admitting a specified result anywhere under the highest reviewed ceiling. They are limits, not measured values.

We matched [observed ratios](media.csv) from [Tables S2 and S4 of the culture medium study](https://doi.org/10.3390/toxics13060439) by full parent structure. We used free-to-nominal ratios only, excluded fish assays and never used fitted values. We found 62 source records for 24 drugs, reused across projects. For Alzheimer’s there were data for 10 unresolved medicines. Only glyburide in the lung and bone searches could gain a pair from any of these [other media](other_media.csv). It missed the gene test in both. A measurement in another medium cannot substitute for the actual experiment. None of these scenarios changes [the report](current.csv).

## How to read the follow-up list

[Measurements](measurements.csv) contains one row per possible follow-up. It describes a best case. A new measurement would have to pass the gene target. Each level already has a distinct qualifying growth reading near it in [PRISM](../bounds/REPLAY.md). At least 100 cancer lines had to be present. We required median growth at least 80% of untreated growth, and the same minimum in A549 for COPD. Cancer cell growth cannot establish safety or benefit. The tissue, time course, exposure, toxicity and functional questions remain open.

- For new levels we require the nominal growth anchor and observed growth concentration range below or at the lowest blood limit and 10 µM. Avoid any new level within a factor of 1.1 of an existing gene measurement. Check the low endpoint and every intervening measurement through the highest estimate. The same two levels must be selected everywhere. For already measured levels retain the original nearest growth check within a factor of two.
- [All local options](options.csv) minimize the number of new readings, then prefer higher concentrations. A level marked **observed** has already been measured. The **needed** levels make up `selected_missing_uM`, split by a vertical bar. `high_growth_ratio` and `low_growth_ratio` refer to those primary assignments. The fields ending in `lung` give A549 growth for COPD.
- [Shared choices](all_choices.csv) feed [all possible menus](grid.csv). Of the 98 plans across projects, two use one new reading and are handled separately. For the other 96 the five-level menu is the smallest that covers them all. Alternative columns show a two-level restriction, a full seven-level grid, and the effect of including a second published peak where available. A blank means no such assignment. [Selected rows](selected.csv) keep one example per size. Maximize coverage first, then the number near the peak, then the median ratio of higher reading to the primary low estimate. No outcome is used to prefer a menu. No two distinct projects share a biological observation.

## Reproduce

With Python 3.11, run here. The original RNA results and cell growth files are protected by [checksums](SHA256SUMS). The checks use the standard library. The last command retrieves the pinned versions unless LUNG, BONE and NEURON point to local Git repositories with those commits.

```sh
sha256sum -c SHA256SUMS
python -B compare_levels.py --check
python -B other_evidence.py --check
python -B schedule.py --check
python -B download.py --check
python -B figures.py --check
python -B test_comparisons.py
python -B ../../build.py --check
python -B ../../test_charts.py
python -B shared.py --check
```

For a full replay set the three repository paths as in the [archive instructions](../extended/REPLAY.md). Use a new WORK directory with that earlier CACHE set to `$WORK/ext`. Install [the pinned packages](../repurpose/requirements.txt) and h5py 3.15.1. Use the same LINCS archive and thread settings. Save the [original supplement](https://pmc-oa-opendata.s3.amazonaws.com/PMC12196727.1/toxics-13-00439-s001.zip) as `$WORK/media/toxics-13-00439-s001.zip`. Its checksum is in [extract.py](extract.py). Run the first command once, then the next two in each project. For a fresh build of the shared schedule run `schedule.py --local` in each project before `schedule.py --rebuild`.

```sh
python -B extract.py "$WORK" --prepare --check
python -B extract.py "$WORK" --check
python -B schedule.py --rebuild --check
```

The extract verifies all 24-hour control identifiers against the earlier archive. The bone project also checks both eligible scores against the raw matrix and releases all 22 matching metadata records in [the bone audit](https://github.com/difflabai/osteoporosis-perturb-gan/blob/main/research/treatment/common_levels/trace.csv). Archive quality exclusions are retained.
