# Reproduce the free fraction comparison

[Plan before replay](https://github.com/difflabai/alz-perturb-gan/commit/861a59c803fe71e342193d8dd2f79b363661b084) · [Group evidence](EVIDENCE.md) · [Interpretation](README.md)

## Recheck locally

Use Python 3.11 and the earlier report environment with NumPy 1.26.4 and pandas 1.5.3. Run from this folder. These steps use only versioned sources. Direct and ParticleGAN 0.18.1 scores come from the [earlier measurements](../missing_levels/measurements.py). No new model fitting, candidate selection or replacement of missing outcomes.

```sh
sha256sum -c SHA256SUMS
python3 -B recheck.py --check
python3 -B revisit.py --check
python3 -B human.py --check
python3 -B robust.py --check
python3 -B download.py --check
python3 -B -m unittest test_free
cd ../..
python3 -B build.py --check
python3 -B -m unittest test_charts
```

## What the calculations mean

* [gaps.csv](gaps.csv) covers every medicine in the earlier **Verify exposure** category. For a blood limit, take the highest recorded level within it and the highest level no more than half that high. The selected pair changes only when crossing one of the recorded levels. Include equality at the lower edge and exclude the next level. We counted separate plates as technical repeats. Each missing level costs two new plate readings and each single plate needs one more. We used the least demanding limit over the interval, including the possibility of no usable level. Coverage alone cannot ensure a result.
* **minimum_readings** uses the earlier upper blood estimate and stays blank if the upper estimate is absent. **floor_readings** adds a best case for the latter drugs by allowing the whole lab range through 10 µM. We added this relaxed analysis after seeing coverage. It puts a lower bound on the amount of work left. The displayed pair at this minimum is one example. There can be several. In the repeated columns we count available plate records at each selected level. Plates need not be shared between levels. Only the individual-well panel determines the minimum. Blank outcome fields mean no selectable pair.
* Across all three projects, of 152 with uncertain exposure, 55 had a usable upper estimate and require at least 165 more readings. For 97 the whole lab range still requires at least 88. The [earlier counts](../equal_repeats/README.md) for 552 other open questions sum to 1,950, giving **2,203** in 704 comparisons under the stated rules. The remaining six have identity disputes. Do not assign them a zero cost. These are drug by plate readings. They exclude controls, unusable results, confirmation, growth, tissue exposure and patient follow-up. A test in one cell system cannot fill the gap in another.
* Selection yielded **488 well pairs** in 70 comparisons and **373 averaged pairs** in 64. They are overlapping ways of looking at existing data. Neither one clears both checks at any allowed pair. For the original model questions the differences are from the symmetric difference of the fixed lists. Remove only previously resolved failures. No favorable selection within a range.
* [linked.csv](linked.csv) identifies all local records. [sources.csv](sources.csv) includes exclusions. Use every active [total record](../media_limits/sources.csv) that still matches the current reference, with every verified positive binding estimate for that drug. Exclude changed sources, unresolved identities and summed topotecan forms. [panels.csv.gz](panels.csv.gz) includes every possible selection for each interval, including a possible lack of a pair. Earlier means using that source’s free range. Other means multiplying the same low and high total by the low and high fractions respectively. These are envelopes. We did not assume a distribution or independence.
* [drugs.csv](drugs.csv) counts each medicine once in a disease. Coverage means at least one selected pair under some estimate. **All** requires every scenario and **At least one** means a subset. **None** means the condition never holds. **No estimate** means it could not be checked. A change means the set of selections per material and source record differed, even if both versions covered some pair. We use the [earlier gene threshold and growth rule](../what_changes/replay.py) for both views separately.
* Pooling lists by disease gives 497 of 1,051 comparisons for 271 of 593 distinct medicines and 562 total-by-material matches. All 497 have at least one exact structural match. Restricting to the 542 exact matches leaves the same gains and losses. In averaged profiles 205 become 201 with 5 gains and 9 losses. In individual wells 219 become 214 with 5 gains and 10 losses. The sets of selected pairs changed for 64 and 75 respectively. No earlier decision is overwritten.
* [revisit.py](revisit.py) first reproduces the proposed pairs and matching growth levels in [the earlier review](../active_parent/compare.py). It checks the same choices against the new fractions. If needed it searches the same menu against **both** sets of estimates. The highest growth observation required can exceed the higher gene level. The [99 checks](study_groups.csv) across all diseases cover 30 of 61 plans and 17 of 32 previously retained plans. They are not 99 people or independent studies.
* [human.csv](human.csv) contains manual extractions including contextual evidence. [human.py](human.py) verifies route coverage, mass, matrix, and units, and adds the earlier riociguat observations. The [results](groups.csv) keep estimated free concentrations distinct from total upper limits. A numeric limit on a specific visit applies to that visit alone. A different route is context only. [robust.py](robust.py) adds a post hoc half-peak stress test for quantitative scenarios plus alternate mass units for tirofiban where available. The threshold is the smallest value needed for **any** pair. Only upper limits and different routes were present in this group, so there is no quantitative stress table here.

## Rebuild the external binding table

Use the [httk 3.0.1 source](https://github.com/cran/httk/blob/675010b93e19588124273f4d2f2540f79557bcbc/data/Tables.RData) and [field definitions](https://github.com/cran/httk/blob/675010b93e19588124273f4d2f2540f79557bcbc/man/chem.physical_and_invitro.data.Rd). Keep Tables.RData in a separate folder. Use rdata 1.1.0, pandas 2.3.3 and NumPy 2.2.6 to run `python3 extract.py FOLDER`. Only the 2,165 unique human Funbound.plasma rows marked measured are used. Some are compiled estimates. Comma-separated triples give a posterior median followed by the bounds of the reported 95% credible interval. For scalars we know only a point. Zero cannot establish a usable free estimate.

Use RDKit 2025.09.6 and openpyxl with [the December 2025 DSSTox download](../outside_growth/REPLAY.md). Set CACHE to the directory containing dsstox.zip and LUNG, BONE and NEURON to the three project roots. The earlier [structure code](../outside_growth/registries.py) is reused. Run `python3 identity.py FOLDER --check`. The two scripts check archive or extraction digests. [identities.csv](identities.csv) counts all 2,165 outcomes. [binding.csv](binding.csv) contains the 291 exact matches and 13 matches after removing allowed salts or hydrates, covering 292 drugs before screening out disputed identity, zero and missing totals. Each table has the originating material identifiers. Compatible structures cannot ensure the same formulation or tissue exposure.
