# Check the new comparison

We saved the [design](https://github.com/difflabai/alz-perturb-gan/commit/626aae80ece5f68788232c2a418d053d91567c1b), [inputs](https://github.com/difflabai/alz-perturb-gan/commit/c144bf73844dfbe3cee3b991185948c48e9bdeb6) and [predictions](https://github.com/difflabai/alz-perturb-gan/commit/6bdd7da393c36657ed1df9dbe71b3acdd683b752) separately. Outcomes for the earlier panel were known. This is retrospective.

Use Python 3.11 with the [analysis environment and source locations](../matched_cells/REPLAY.md). For a fresh extraction, follow that guide to obtain the 205,223 LINCS measurements, then add `--cache PATH` to the first Python command. The cache must contain the corresponding detections file and instances.npz. The original source analysis stays unchanged.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
sha256sum -c --quiet SHA256SUMS
python -B choose.py --check
python -B make.py --check
python -B learn.py --replay --check
python -B judge.py --check
python -B -m unittest test_levels
python -B ../../build.py --check
```

With torch and [ParticleGAN 0.18.1](../repurpose/release.py) installed, omit `--replay` to check all proposals from scratch using the original CPU search. The analysis uses the same donor patterns throughout.

* [All drugs](all_drugs.csv) contains one row per original medicine. The uncapped columns still have the 1.25 µM ceiling. The main levels also use the lower blood estimate. The field previously_in_range counts only the old model panel at its previous levels. A medicine without an old predictor gets priority in added_without_predictor, even if its pair also changed. This prevents double counting. A blank means unobserved. [All level choices](coverage.csv) include development drugs.
* [Features](features.csv) come from other lines only. Scores are centered negative correlations with the original measured or generated donor pattern. For each line take the weaker of the first and remaining plates at each level and the weaker of the two levels. Across lines, use the median, mean, best, worst and fraction above zero. Also average the lower of the two first readings and the lower of the two remaining readings. These seven summaries for each pattern plus two log levels give 16 features. Recompute all scales using training drugs only. The previous six-feature regression matches all shared predictions within 1e−12.
* Match [selections](lists.csv) to [outcomes](outcomes.csv) by panel and drug ID. The main panel is in range. The label without cap means the secondary comparison. Groups previous and added restrict to drugs with or without archived predictions. For each subset keep the original order and break ties by drug ID. The panels share many drugs. Never add their sample sizes together. See the [growth checks](cap_growth.csv.gz) and [conflicting evidence](cap_warnings.csv.gz). One reading cannot count twice for a favorable growth result.
* A repeat requires the first plate and the remaining plates together to clear the reference cutoff at each concentration. Plates can be shared across levels. Technical replicates never add donors. For the direction comparison we count a positive minimum across all four readings. The primary metric is Spearman correlation to the weakest measured reading. A constant prediction has no informative order and is scored zero in the table. Compute intervals from 2,000 paired draws of complete families with replacement, dropping undefined correlations. The intervals describe prediction differences on these drugs. They omit fitting uncertainty and cannot establish patient benefit. See [the decision](decision.json).
