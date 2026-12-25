# Reproduce the Alzheimer’s simulations

The [first plan](PLAN.md) fixed the scores before comparing predictions with measured drug responses. We saved [predictions](https://github.com/difflabai/alz-perturb-gan/tree/8356c58c0cf02d0aa24243d68cea7b40fade1f08/research/treatment/simulation/predicted), then [measured-input lists](https://github.com/difflabai/alz-perturb-gan/tree/30c9a987247a51b2ff0ca125161d464b088366d0/research/treatment/simulation/measured) before grading the lab screens. The [follow-up plan](LEVEL_PLAN.md) and [higher-level ranks](https://github.com/difflabai/alz-perturb-gan/tree/14bf83741c4b1aa0987bc5c839228a8af7ed208e/research/treatment/simulation/levels/high) precede the comparison with the lower concentration. Earlier work used these public archives. This is retrospective, even though this run saved each list before grading.

## Replay the public results

Use Python 3.11 in the directory containing this file. The [exact versions](predicted/lock.json) include NumPy 1.26.4, pandas 1.5.3, SciPy 1.16.0, RDKit 2025.9.6, scikit-learn 1.4.2, ParticleGAN 0.20.0 and PyTorch 2.14.1. Use one CPU thread for each math library. The public tests use the released aggregate gains. You can replay rankings, recompute the chemistry predictions and rescore the complete panel without individual human data.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -B -m unittest test_simulation test_levels test_results
python3 -B simulate.py check-predictions
python3 -B simulate.py check-measured
python3 -B response.py --check
python3 -B assays.py --check
python3 -B levels.py high --aggregate
python3 -B levels.py low --aggregate
python3 -B consistency.py --check
python3 -B register.py --check
```

Exact replay of the lock file includes the software version strings, down to the local PyTorch build. The tests can also verify the aggregate rankings on other builds. The [training split](predicted/split.csv) names every excluded or reserved parent. The model hashes in [the receipt](predicted/models.csv) refer to existing generator files. We release no new weights, donor rows or per-person coordinates.

## Rerun the model and the external checks

Prepare the original inputs in private directories outside the checkout. Use the same preprocessing as the [tissue model study](../current_v17/FORMULATION_CHECK.md). Reproduce the [PsychAD and SEA-AD preparation](../current_v17/SEATTLE.md#reproduce) for the shared gene panel. Use the directory with psychad-neurons.h5ad as SOURCE, the shared fold directory as CACHE and the verified Seattle inputs as OTHER. For LEVEL_SOURCE use SOURCE and for LEVEL_OTHER use OTHER. The donor checks use the project’s original dependencies for HDF5, spreadsheets and columnar files where required.

Set LINCS to a directory with geneinfo_beta.txt and cp_coeff_mat.gctx from the [archive instructions](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/lincs/REPLAY.md). The drug matrix is about 36 GB. The program checks its SHA-256. The first screen uses the existing [processed profiles](../wider_tests/REPLAY.md). Execute each command as a separate process.

```sh
python3 -B simulate.py predict --source "$SOURCE" --cache "$CACHE" --check
python3 -B simulate.py measured --source "$SOURCE" --cache "$CACHE" --check
python3 -B external.py --source "$SOURCE" --other "$OTHER" --check
python3 -B levels.py high --source "$LEVEL_SOURCE" --cache "$CACHE" --lincs "$LINCS" --check
python3 -B levels.py low --source "$LEVEL_SOURCE" --cache "$CACHE" --lincs "$LINCS" --check
python3 -B level_test.py --source "$SOURCE" --other "$LEVEL_OTHER" --lincs "$LINCS" --check
```

## Interpret the numbers

* The same RNA direction and step size enter the population and observed-average comparisons. The per-model gain equals 100 times the decrease in average distance divided by the starting average distance. Every generated start is compared to every reference point. This is a finite translation of a gene pattern. All cells receive the same assumed change. It cannot predict changes in cell abundance or the size of a treatment effect.
* A perfect score for the direction check would be a cosine of 1. We set the external cutoff at 0.05 and required positive similarity between the two drug responses. These cutoffs describe a screen. The two levels are measurements of the same medicine. They add no people. See [paired observations](levels/paired.csv) and the [calculation](level_test.py).
* [Precision intervals](comparison/methods.csv) use 5,000 paired resamples of chemical families. Resamples with no positives cannot estimate average precision. The table counts these omissions. Unknown labels do not count as failures. Our binary check has no missing labels for the selected panel. Other outcomes, including growth and tissue exposure, can still be unknown.
* [External tissue intervals](comparison/cohorts.csv) use resampled people or paired cultures. The [other concentration study](levels/external.csv) uses whole people for brain and lung or unpaired samples for bone breakdown. The separate tissue measurements are untreated references. Their uncertainty does not include variation in the drug measurements.
* The [agreement check](consistency.py) is an additional analysis after looking at the results. It joins high and low shifts by medicine, training split and seed before counting a success. The [control totals](levels/controls.csv) refer to the full panel. The [locked comparison](levels/methods.csv) grades the original three choices for each rule against external RNA. These are different questions.
* Code and results stay distinct from historical reports. Running `python3 -B research/build.py --check` from the project root checks the public report with the usual Pandoc setup. It does not train models.
