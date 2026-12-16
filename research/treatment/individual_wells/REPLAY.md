# Reproduce the individual RNA comparison

Use the [plan](PLAN.md), [locked input hashes](SOURCES.sha256) and [analysis of the original samples](../quality/README.md) for context. The initial study used [SigCom](https://academic.oup.com/nar/article/50/W1/W697/6582159) characteristic directions. [L1000](https://pmc.ncbi.nlm.nih.gov/articles/PMC5990023/) also reports individual and combined normalized gene measurements. The same underlying experiments can give different answers under these summaries. The tests below compare the summaries. None counts as an independent replication of the disease effect.

## From one repository

Use Python 3.11, NumPy 1.26.4 and pandas 1.5.3 in this directory. The checks operate on uncompressed records. Generating the website also requires the existing project dependencies.

```sh
set -e
python -B locked_wells.py
python -B tables.py --check
python -B recheck.py --check
python -B agreement.py --check
python -B -m unittest test_wells
python -B ../../build.py --check
python -B ../../test_charts.py
```

## From the public measurements

Use fresh checkouts of [COPD](https://github.com/difflabai/copd-perturb-gan), [osteoporosis](https://github.com/difflabai/osteoporosis-perturb-gan) and [Alzheimer’s](https://github.com/difflabai/alz-perturb-gan). Set LUNG, BONE and NEURON to their absolute paths, CACHE to a dedicated writable directory, and LINCS to the [metadata directory](../extended/REPLAY.md). Put [instinfo_beta.txt](https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/instinfo_beta.txt) in LINCS along with [geneinfo_beta.txt](https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/geneinfo_beta.txt), [siginfo_beta.txt](https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/siginfo_beta.txt) and [compoundinfo_beta.txt](https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/compoundinfo_beta.txt). Use RDKit 2025.09.6, requests and h5py 3.15.1 in addition to the packages above. Use a filesystem supporting sparse files. The metadata check temporarily represents the 89 GB archive as a sparse file. The downloader only transfers the index and ranges needed for these searches and can resume. It checks server version tags, byte ranges, both axes and the three extracted arrays.

```sh
set -e
export LUNG BONE NEURON CACHE LINCS
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$LUNG/research/treatment/individual_wells"
python -B roster.py "$CACHE" "$LINCS/instinfo_beta.txt"
python -B download.py "$CACHE"
python -B project.py "$CACHE" --check
python -B other_views.py "$CACHE" --check
for repo in "$LUNG" "$BONE" "$NEURON"
do
  cd "$repo/research/treatment/individual_wells"
  python -B recheck.py --check
  python -B agreement.py --check
done
python -B overview.py --check
```

The alternative disease comparisons in other_views.py apply only to COPD and osteoporosis. We added them after seeing the new scores, using each project’s [prior follow-up rule](../repurpose/FOLLOWUP.md). The [joint summary](overview.csv) appears in all three reports and counts once.

## Audit trail

1. **Individuals.** We matched 27,276 samples in the listed searches and 4,424 calibration samples. The public [individual matrix](https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/level4/level4_beta_trt_cp_n1805898x12328.gctx) contained every ID. All 978 landmark genes aligned by exact identifier and symbol. We found no nonfinite values or −666 sentinels. Of 31,700 samples, 56 had flat expression across all landmarks. All 56 failed quality control. [Well scores](well_scores.csv.gz) are blank for failed samples. Separate valid detections of the same RNA well were averaged first, then wells within a plate, then plates within the same drug and exact level. Scores come from averaged vectors. A score of an average need not fall between individual scores.
2. **Controls.** [Same-plate solvent wells](solvent_wells.csv.gz) came from [9,913 DMSO samples](https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/level4/level4_beta_ctl_n188708x12328.gctx), including 20 flat profiles that all failed quality checks. We used only individually passing wells, merging detection repeats. A solvent crossing the cutoff is a warning about background signal. It cannot serve as a formal false discovery rate for selected medicines. For a sensitivity check we subtracted the mean solvent vector before projecting each treatment plate. An adjusted level requires at least four unique solvent wells on **every** contributing plate.
3. **Other summaries.** We found all 13,058 linked [combined profiles](https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/level5/level5_beta_trt_cp_n720216x12328.gctx). We used only accepted [profiles](profiles.csv.gz) in their average. In [averages](averages.csv.gz), accepted and rejected refer to the status of the combined profile associated with individually passing samples. No rejected combined profile supplied an expression score. A plate can contain samples from both groups. The [original signatures](../extended/concentrations.csv.gz) are another summary of related data.
4. **Thresholds.** For each study take the compounds in the original fit split that remain in development after the [expanded family exclusion](../growth_transfer/families.csv). No family of a listed drug contributed to the cutoff. Calibration and evaluation can share plates. Compute negative Pearson correlation on the available original disease genes and separately on the [prior ParticleGAN 0.18.1 reconstructions](../repurpose/contrasts.csv.gz). Use the 90th percentile on development drug averages at 10 µM or 0.05, whichever is higher. [Cutoffs](cutoffs.csv) are study and representation specific. The direct threshold is primary. The separate threshold on the generated profile is a sensitivity check. The original cutoff is shown only as another sensitivity check for the individual scores. No new model fit or selection occurred.
5. **Pairs.** [Levels](levels.csv.gz) includes every usable concentration and the original PRISM check. Recheck each previously selected [pair](original.csv) at its original concentrations. For an additional analysis, reselect levels including newly recovered readings in [windows](windows.csv) at the lower estimate, every dose boundary and the upper estimate. A zero lower bound supplies no positive concentration. Use the highest observed concentration at or below the boundary and the highest at most half as high. An answer must hold throughout the interval. We never infer coverage from a total-only upper bound. The [open rows](open_levels.csv) and counts of additional levels use the lower free estimate. [Plans](plans.csv) checks both levels, including those already put on hold. A nearby match may be outside the blood estimate. It never fills an exact test.
6. **Agreement.** In [plates](plates.csv.gz), rank is a deterministic hash, unrelated to calendar time or score. On previously listed drugs with two or more usable plates at the exact same level, compare the first plate to all others averaged. The [agreement table](agreement.csv) weights each tested level equally. The majority rule predicts every reading will fall short. Gain is the change in accuracy against that rule. We resampled chemical families with all their drugs and concentrations 2,000 times. Intervals require ten families and at least 1,900 defined estimates. Estimates with few positive readings are particularly uncertain. [Per-drug and family counts](by_family.csv.gz) and [all decisions](review.csv) include mixed results.

An aggregate passes only above the cutoff. For a repeated pair, each level needs two distinct passing plates. A positive requires the aggregate and every plate to pass at both levels. A negative requires at least one level where all plates and the aggregate fall short. Other outcomes remain mixed or incomplete. The summary columns describe the gene check. Growth warnings, patient outcomes, smoking history, tissue exposure and safety remain separate.
