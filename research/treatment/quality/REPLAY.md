# Reproduce the repeat check

## From the saved tables

Use Python 3.11 in this directory. The analysis uses the standard library and the existing [exposure rules](../bounds/resolve.py). No model training or web access is needed.

```sh
python3 -B repeat.py --check
python3 -B -m unittest test_repeat
python3 -B ../../build.py --check
python3 -B ../../test_charts.py
```

[Input hashes](SHA256SUMS) include the original levels, outcomes, order comparisons and the sample extract. The [plan](PLAN.md) separates the exploratory recovery work seen beforehand from the comparison on selected levels. After this check we also counted how often one already repeated miss would rule out every original pair, and which exact or nearby planned measurements had any passing sample. These additional counts are descriptive. All earlier result categories and ranking denominators stay frozen.

- [Sample inventory](wells.csv.gz) records every linked assay sample, including those behind rejected profiles. We use the source’s individual `qc_pass` value. `profile_pass` is a different flag on the combined profile. Separate samples at a shared RNA plate location never count as another plate.
- [Levels](levels.csv) counts unique passing plates and samples from accepted profiles, plus the minimum number of such plates per profile. The all-pass sensitivity requires two plates at each level and every listed sample passing. A sample listed under a combined profile need not have contributed to it with equal weight. We cannot determine its individual gene score from these data.
- [Windows](windows.csv) lists every choice after removing levels without two passing plates. A boundary is the concentration at which the higher selection changes, including the one active at the low end of an interval. Always respect the original blood bounds. Repeated boundaries for the same medicine are not additional experiments.
- [One row per medicine](quality.csv) keeps the prior verdict, technical support, and results after reselecting levels. A blank is inapplicable, zero means tested and absent for a binary flag. `fixed_repeated_miss` means at least one already repeated level missed the gene target in every original pair. `levels_to_repeat` counts distinct original concentrations with fewer than two passing plates, before considering substitutes. The final columns use **all** profiles for unresolved entries with blood estimates, including rejected ones. They report possible coverage and quality, never a measured direction. A pair of nearby levels is feasible only with distinct plates within each band and a twofold separation between the closest endpoints of the bands. If several exist we show one minimizing the sum of the two ratios. No interpolation.
- [Order comparison](order.csv) replays the [original choices](../first_result/choices.csv). Each rule uses only matched medicines, always at the original levels, with ties going to the lower level. An unfinished fit has no result. No method gets credit for the alternative concentrations. Chemical families can span projects.

## From the original sample metadata

Use the [pinned environment](../requirements.txt) and set `LUNG`, `BONE` and `NEURON` to the three project roots. Follow the [original source instructions](../extended/REPLAY.md) for `LINCS`, including [compound metadata](https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/compoundinfo_beta.txt) and [signature metadata](https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/siginfo_beta.txt). Download the [sample metadata](https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/instinfo_beta.txt) to a separate folder. The common extractor verifies all three SHA-256 digests, uses the original structure mapping and checks all accepted profile IDs and exact concentrations against the original frozen study.

```sh
cd "$LUNG/research/treatment/quality"
python -B extract_wells.py /path/to/instinfo_beta.txt
```

Use `--write` in a separate checkout to replace all three extracts. The check compares the uncompressed CSV content. [LINCS data releases](https://clue.io/data/CMap2020#LINCS2020) and [data levels](https://lincsproject.org/LINCS/tools/workflows/find-the-best-place-to-obtain-the-lincs-l1000-data) distinguish sample metadata from the individual gene measurements. This replay does not assume access to any individual expression matrix.
