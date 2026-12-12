# Replay the two cohort checks

Run in this directory, with a local folder outside Git for public cell and cognition data. Use the pinned [Census environment](../current_v17/census-requirements.txt) for PsychAD collection. For Seattle use the [specific SEA-AD releases](sea_sources.csv) with the [study and cohort citations](SEATTLE.md). The four cell-type files reproduce subsets of the whole atlas. Never append both copies. Only summary statistics, model parameters and checksums are committed.

```sh
export DATA=/path/to/local/vascular
python -B collect.py "$DATA" microglia
python -B collect.py "$DATA" endothelium
```

Switch to the [treatment environment](../requirements.txt), including ParticleGAN 0.18.0 and the frozen [ALZ Unified v17 settings](../formulation.json). The two shared cell-type readers verify a fixed release, ontology names and selected nuclei. The fitted models are reusable on the specified training folds. With the default flags the scripts check saved predictions and figures of merit. Use a fresh checkout and a fresh local data directory for a complete download.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B -m unittest discover -p 'test_*.py'
python -B vascular_model.py "$DATA"
python -B signal_test.py "$DATA"
python -B cross.py "$DATA"
python -B anticipate.py "$DATA"
python -B holdout.py "$DATA"
python -B sea_data.py "$DATA/sea" --fetch
python -B trajectories.py "$DATA/sea"
python -B lipids.py "$DATA/sea"
python -B stability.py "$DATA"
python -B visual.py
```

[Matched donors](receipt.json) supplied all fitting data. To refit in an isolated copy without saved weights, run `vascular_model.py "$DATA" --train` and then replay. The 3,000-step separate fits use 1,500 updates per class. The two model families use different numbers of parameters. Cells, seeds, hidden states, bootstraps and repeated visits never increase the number of people. Numerical byte comparisons can vary on a different library stack.

The Seattle code checks source bytes, raw integer counts, diagnosis, sex, age group and postmortem interval. Age and interval groups use indicator variables. For the secondary dementia contrasts, resample within cognitive groups. For the vascular comparison, adjust additionally for dementia, endothelial counts and depth. Ages and brain banks differ between studies. Uncertainty intervals do not cover all selection, annotation or assay differences.

The [repeat analyses](ROBUSTNESS.md) use a second bootstrap seed. This accounts for small differences in interval endpoints between `sensitivity.csv` and `sea_slopes.csv`. The figure takes the original base intervals and the sensitivity intervals with pathology. Matching the image bytes also requires the same DejaVu Sans fonts. The later stability check recovers each two-seed forecast exactly before repeating it by seed or after omitting one training fold. It compares the length of each 12-gene difference to the direct forecast before normalization.
