# Checking the material and keeping earlier results reproducible

This is the identity part of the [retrospective plan](https://github.com/difflabai/alz-perturb-gan/tree/125fe4abae2f87ab0bf914d252e2c5c16317fb12/research/treatment/available_peaks). The tests about adding measurements and finding more blood data are separate. We noticed the formatting issue while doing this check. Applying it to previously counted results, looking in older releases, checking the trial aliases and replaying the searches are follow-ups to that observation. This is not a new held-out model evaluation.

## Quick replay

From this directory, with Python 3.11 or newer and the published files, run

```sh
python3 -B identity.py --check
python3 -B history.py --check
python3 -B collisions.py --check
python3 -B replay_names.py --check
python3 -B test_identity.py
sha256sum -c SHA256SUMS
```

The checks compare decompressed contents for reproducibility. The manifest checks the saved files. Run `python3 -B research/build.py --check` and `python3 -B research/test_charts.py` at the repository root to verify the chart, lookup and earlier snapshots.

## From the original sources

Use [LINCS 2020](https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/compoundinfo_beta.txt) as LINCS/compoundinfo_beta.txt. Put the two compressed pert_info files from [GSE92742](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92742) and [GSE70138](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70138) in LEGACY. See [the earlier checks](../paired_cells/REPLAY.md) and [original input hashes](history.py). Use the [Open Targets 26.09 catalogue and ClinicalTrials.gov snapshot](../other_trials/REPLAY.md) with TARGETS and CACHE defined there. Use RDKit 2025.09.6 and pandas 1.5.3 with a parquet reader.

```sh
python3 -B identity.py --source "$LINCS/compoundinfo_beta.txt" --check
python3 -B history.py --source "$LINCS/compoundinfo_beta.txt" --legacy "$LEGACY" --check
python3 -B collisions.py --source "$TARGETS/drug_molecule/00000000.parquet" --check
python3 -B replay_names.py --cache "$CACHE" --check
```

1. **Scope.** Start with 5,851 [eligible profiles](../extended/signatures.csv.gz), including drugs outside the product list, and 493 [excluded profiles](../extended/excluded.csv.gz). Include every listed [well](../individual_wells/well_scores.csv.gz), even those omitted in the first screen. The same ID can appear in more than one project.
2. **Identify the parent.** [structures.csv.gz](structures.csv.gz) records row numbers, names and keys. Compare the posted InChIKey with the one computed from the supplied structure. Apply the original rule to remove small counterions only when there is one unambiguous larger carbon component. Neutralize with RDKit and keep full keys. A shared name, a salt name alone, a synonym or a connectivity match is a lead for review. No pooling. The looser alternatives count unique extra levels under the lower free peak in the [earlier blood review](../exposure_gaps/current.csv). They ignore gene scores, growth and whether the new level would replace an existing one under the choice rule.
3. **Check discrepancies.** [historical.csv](historical.csv) covers every listed ID we could find in the older versions, plus unlisted IDs with absent or conflicting fields. Require the exact BRD ID, identical old and new posted keys, an older structure that reproduces the posted key and a precise account of the text change. In this export, deleting backslashes in the older structure gives the newer text exactly. The older parent key must also agree with enrollment. No additional archived parent matched the product list this way. [Material decisions](material.csv) cover 200 drug–ID combinations. 180 agreed on the first check and 15 had older support. Their combined total counts ID matches, not independent evidence about benefit.
4. **Revisions.** Keep published profile scores and the [earlier screen](../exposure_gaps/current.csv) intact. Set aside all levels affected by disputed profiles, including entire mixed averages. In this project that removes 2 profiles from consideration. No affected drug retains a comparable pair in range. The [revised report](current.csv) has a separate *Check drug form* filter. Its individual, partial and repeat downloads exclude these medicines. Older files and model lists stay available with their original counts. The flag, growth, binding and original ranking downloads are historical. Use [the crosswalk](adjustments.csv) before interpreting them. Where a disputed ID occurred only in an individual well, keep the published panel and flag that well separately.
5. **Trial links.** We found 0 protocol matches and 0 more treatment-group matches involving an extra alias that also names a different parent in the catalogue. Hold such aliases out even if one might be legitimate. Search again from the 40,812 saved records, allowing a second, unambiguous term to recover the link. [Replayed search](after_names.csv) · [Original selection](../other_trials/frozen.csv). We verified equality by trial and drug ID for all 308 reviewed links. This check covers the expanded synonyms and brands. The original product search, descriptions of mixtures and other naming errors still need manual review. A name match never verifies who took a drug.

## Across the three searches

We checked 33,504 included and 2,795 excluded profiles. The individual study also supplied 27,276 listed wells. On the product lists there were **604 distinct lab IDs**. The structure fields agreed for 563. Older files supported 35 more and retained 493 profiles for 34 medicines. Four IDs described a specific form where the product reference did not. One lacked a matching older record and another had conflicting fields even in the older file. None of this checks the contents of a physical vial. Some forms can interconvert. See [the ranitidine example](README.md).

As a further sensitivity check, we consulted the [Broad Drug Repurposing Hub](https://repo-hub.broadinstitute.org/repurposing) sample annotations dated 18 August 2025 ([Corsello et al.](https://doi.org/10.1038/nm.4306), non-commercial research use). Its entries for alfacalcidol support the posted key. Many BRD prefixes point to multiple sample identifiers. We found no full sample match in the listed wells using the manufacturing field against current or deprecated Hub sample codes. No Hub record entered the panel, and we do not redistribute the sample file.

The uncorrected count across projects was 339 misses, one study-dependent result and 711 open questions. The stricter count is **338 misses, one study-dependent result and 712 open questions**. This is 1,051 drug–project observations on 593 different medicines. Counting multiple projects or rerunning a model does not increase the number of biological donors.
