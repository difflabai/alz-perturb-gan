# Replay the image comparison

[Initial plan](https://github.com/difflabai/alz-perturb-gan/tree/2f22cd8955882ee6b0d14113a53e152598ef4cb8/research/treatment/image_counts) · [Position checks after seeing controls](https://github.com/difflabai/alz-perturb-gan/tree/1e7a43a0229f136841d0cc926ee14e26535a2afa/research/treatment/image_counts) · [Frozen ranks before opening listed outcomes](https://github.com/difflabai/alz-perturb-gan/tree/1af21c5709ec9e54842b41d3bb52b961fa441e1a/research/treatment/image_counts) · [Input and forecast hashes](frozen.json)

## From this repository

Use Python 3.11, pandas 1.5.3 and NumPy 1.26.4 from this directory. The website needs the usual report dependencies. This folder includes ranks, counts for individual wells, control results and sensitivity checks.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -B rank_images.py --check
python3 -B judge.py --check
python3 -B match_levels.py --check
python3 -B -m unittest -q test_image_counts
python3 -B ../../build.py --check
python3 -B ../../test_charts.py
```

## From public sources

Use the [training dependencies](../repurpose/requirements.txt) including PyTorch 2.14.1 on CPU. Set LUNG, BONE, NEURON and BRIDGE as for the [previous chemical and cell kernels](../growth_transfer/REPLAY.md). Use the [original input preparation](../repurpose/REPLAY.md) for PC3 and MCF7 without any target labels in this comparison. PRODUCTS contains the copd, osteo and alz subdirectories with other.npz. IM is an empty absolute work directory outside the repositories.

```sh
export PYTHONHASHSEED=0
rev=061870127481dcd73c29df85ebcfddeac2ed0828
mkdir -p "$IM"
curl -fsSL "https://codeload.github.com/broadinstitute/lincs-cell-painting/tar.gz/$rev" -o "$IM/archive.tar.gz"
printf '%s  %s\n' 4425c6b90f978247229ad65fd4d086359efc897cc6dc5b6ae675bb7d357bc851 "$IM/archive.tar.gz" | sha256sum -c -
tar -C "$IM" -xzf "$IM/archive.tar.gz" --strip-components=1 --wildcards \
    '*/metadata/platemaps/*' '*/metadata/moa/clue/repurposing_samples*.txt' '*/profiles/cell_count/*'
python -B extract_counts.py register --check
python -B extract_counts.py development --check
python -B representations.py --check
python -B generator_study.py 22 --check
python -B generator_study.py 251 --check
python -B rank_images.py --check
python -B extract_counts.py listed --check
python -B judge.py --check
python -B match_levels.py --check
```

We used the counts that [Broad’s LINCS project](https://github.com/broadinstitute/lincs-cell-painting/tree/061870127481dcd73c29df85ebcfddeac2ed0828) extracted from the images. The [study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10246468/) reports six assay concentrations. We used the full batch 1 count files and the six standard positions in descending order. The paper’s overlap with RNA studies is a different subset. We did not count individual cells again or assess raw images. Both RNA and imaging can share a layout, compound reagent and systematic error.

## Coverage and limitations

* [Plate inventory](plates.csv) contains 140 planned plates with 136 measured. One P01 well is absent. [Stock history](materials.csv) records 1,568 six-position samples after separating the recurring reference wells. The four manifests dated 20170327, 20180516, 20180907 and 20200324 excluded 27 with no matching record and 150 with conflicting structures. Another 552 lacked a full parent match, 3 failed quality, 5 lacked the fixed series and 74 were related to reserved drugs. We kept 757 in total, including 384 development and 373 listed. The earlier panel supplies the [family mapping](../growth_transfer/families.csv). A full InChIKey match cannot verify a physical sample.
* [Controls](control_summary.csv) span 3,264 solvent wells and 1,632 wells per reference sample. The two recurring reference stocks at about 20 µM had median counts near 4% and 2% of the solvent values. All reference wells and 355 solvent wells fell below 80% of the plate solvent median. The repeated reference stock BRD-K50691590-001-02-2 is separate from the six-level bortezomib stock BRD-K88510285-001-11-1. They share a drug name but the recorded structures differ. Controls never train the model as labeled drug observations.
* The [raw listed counts](listed_wells.csv.gz) cover 10,722 drug wells. The [two-level results](all_drugs.csv) include 63 warnings, 27 stronger warnings and 22 still eligible after also omitting outer columns. Of 112 [solvent comparisons](blanks.csv), 7 triggered, none at the stronger standard. The baseline includes the solvent being tested. Two batches cannot exclude a repeatable location effect. The stricter rule omits unsupported positions. Its zeros include drugs with insufficient support for the stronger claim. In the primary columns −1 means unknown and 0 means no warning. The relative check applies only at the two highest levels. It can miss persistently low counts.
* The [coverage table](coverage.csv) uses the earlier conservative [blood estimates](../parent_levels/current.csv) and [individual gene measurements](../individual_wells/README.md), including some earlier singleton observations. Zero or unknown blood bounds cannot admit an exposure. The nearest prior PRISM anchor must be within twofold, as in the earlier study. The nominal sensitivity check accepts RNA labels rounded to 2–9 decimal places from the original ladder. The primary links require a ratio no greater than 1.25. Each pair needs distinct levels on both sides and both measurements within the blood estimate. The closest readings can still have different exposure duration, cell type and free fraction. A match between platforms cannot turn two tests into biological replicates.
* The [new comparisons](new_pairs.csv) are the subset with an incomplete earlier result and two gene measurements missing PRISM coverage. We checked their initial readings after the main count. All other projects’ observations stay out of that table. Each project links the same physical image study to its own drug search. Never add the three denominators to count different people or drugs. No patient outcome or treatment verdict changed.

## Model comparison

[Inputs](representations.py) use development-only centering and estimates, a unit ridge penalty and the prior [frozen representations](../growth_transfer/model.py). Direct PRISM scores use the smaller shortfall at the two levels or its development mean when missing. For the RNA strength and alignment predictors we use profile norms and cosine similarity. The RNA ridge model combines profile similarity with standardized features and missing indicators. We retained the first available profile per source cell line across the three original projects in lung, bone and brain order. The combined kernel gives equal weight to growth, RNA and six chemical and cell representations. Its measured alternative drops the generated representation. The cell encoders may have encountered a test compound before.

The generator uses the released trainer. The diagnostic probes at fixed checkpoints have separate random streams. Our [ranking script](rank_images.py) uses the same 16 forecast coordinates for all search strategies. It scales scores within the cross-fitted development set, takes the best 24 of 64 on folds 0–2, then four and one using folds 3 and 4. The first stage sees cross-fitted predictions, not a separate validation cohort. Average precision groups tied scores. We report rank correlation only when the score varies. The named PRISM controls are constant in the subset without earlier data, where ties follow drug ID. No model met the [declared requirement](PLAN.md). The [paired intervals](comparisons.csv) condition on the selected lists and only reweight families or layouts. They omit selection uncertainty. With ten out of ten for two lists, the conditional difference is always zero. That does not imply identical future performance.

[Concentration summaries](all_levels.csv) · [47-method comparison](MODELS.md) · [Results here](README.md)
