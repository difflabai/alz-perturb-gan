# Recheck the five picks

Use Python 3.11 with NumPy and pandas in the [treatment environment](../requirements.txt). From this directory run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B predict.py --check
python -B assess.py --check
python -B -m unittest test_readouts
sha256sum -c SHA256SUMS
python -B ../../build.py --check
```

The files referenced by [freeze.json](freeze.json) live in the same repository. The first command reads frozen scores and drug profiles only. It checks every concentration, rank and first-five list. Remove the two analysis scripts’ check flags to regenerate data. The second script compares the new adjudications with every previous eligible compound and level. It checks for missing IDs and keeps inconclusive outcomes unresolved.

* The [profile construction](../lincs/PROTOCOL.md) gives cell lines equal influence. A profile may combine concentrations different from the one tested. The nearby analysis requires at least one line within a factor of two of each remaining anchor. It removes unsupported drug levels and ranks again. It leaves the saved vectors and percentile scales unchanged. It is a coverage check. It cannot guarantee equivalent exposure across cell lines.
* [The new scores](predict.py) use centered correlations with exact shared genes. In the combined methods, half the rank comes from the primary direction. The other half comes from the archived chemistry and CellGemma predictor. This predictor uses the difference between two cell inputs for each drug after blank correction. The generated inputs have a [release replay](../current_v17/RELEASE.md). No new neural training or CellGemma inference is claimed in this analysis.
* In [results.csv](results.csv), `all` is the main comparison. The first five determine hits and unresolved slots. `max_hits` counts all unresolved slots as potential hits. `flags` counts suppressed airway growth or a low metabolic signal in the formation study. There is no separate flag for the six-condition neuron test. The count in `hit_any_level` gives credit at either airway level. It cannot change the selected-level outcome.
* Average precision gives more credit for confirmed compounds near the top. It excludes unresolved outcomes, credits either measured airway level and uses the fixed order for ties. It differs from a five-slot yield. Each of 10,000 paired draws resamples whole families with replacement. The intervals use draws with at least one positive. Resampling does not retrain the models, correct for inspecting many comparisons or represent patient variation.
* [First-five overlap](overlap.csv) separates the same compound from the same compound at the same level. The [formal decision](decision.json) applies only to the primary direction. The other rankings are comparisons. Crystal form, local active exposure, toxicity, patient benefit and availability require separate evidence.
