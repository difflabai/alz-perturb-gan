# Verify the comparison

The [plan](https://github.com/difflabai/alz-perturb-gan/commit/6ef23845c84595d53c2c03f4ffb441eba02c66a5), [identities and fitting rules](https://github.com/difflabai/alz-perturb-gan/commit/47d4c625e49f7aadbc4d3f489509e59d16e29cb2) and [predictions and orders](https://github.com/difflabai/alz-perturb-gan/commit/6625736b4dcf28502f7a5a13fd6a2abee2e5da0c) were committed in sequence. This is a retrospective check. The outcomes already existed. The models did not see the held lower reading. We added the comparison with earlier scores after the main evaluation.

We used 24-hour NPC measurements from the [individual wells](../individual_wells/REPLAY.md) with exact drug matches and the [shared plate rules](../shared_tests/REPLAY.md). For each drug we used 10 µM and the nearest qualifying concentration within a factor of 1.25 of 1 µM. The features include 12 fixed scores from [the listed-drug study](../repurpose/REPLAY.md), including CellGemma, plus four views of the higher reading. The earlier lists are evaluated on the same drugs but did not have the same inputs or target. They have no comparable error column when they supplied ranks alone.

We used 57 development drugs in 55 families from the [wider archive](../wider_plates/README.md). Development predictions use the original out-of-fold values. New transformations, model selection and calibrations used only this development set. The held drugs and chemical families do not occur in that set. Reuse of the earlier models and prior access to outcomes limit the strength of any inference. See [selection and calibration](MODELS.md).

## Local replay

From this directory, use Python 3.11.17, NumPy 1.26.4, pandas 1.5.3, SciPy 1.16.0 and scikit-learn 1.4.2. For a CPU refit use the [original search dependencies](../repurpose/REPLAY.md), PyTorch 2.14.1 and ParticleGAN 0.18.1 with unified_v17. The repurposing job has a separate CPU configuration. This lower concentration fit used default CPU math and one thread. The ordinary site build reads stored results.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset MKL_CBWR
sha256sum -c --quiet SHA256SUMS
python -B source_panel.py
python -B fit.py
python -B fit.py --refit
python -B score.py
python -B earlier.py
python -B -m unittest test_dose
```

The default compares the files. Add `--write` to a generation command to regenerate files in a separate checkout. Refit verifies [the proposal history](proposals.csv.gz), [attempts](attempts.csv), selections, learning curves and predictions. Floating point or compression differences between machines can affect exact hashes. The [frozen inputs](inputs.csv) have level metadata and high readings only. The [held forecasts](predictions.csv), [rankings](orders.json) and [intervals](intervals.csv) are verified against [the lock](lock.json) before scoring.

A score is the negative centered cosine against the measured disease direction. The combined score is calculated after combining expression profiles. It need not lie between the two component scores. The first plate is chosen by a fixed hash. Other plates contribute equally. The main cutoff is 0.050000 and the alternative cutoff trained near 1 µM is 0.050000. Exceeding the cutoff requires a strict inequality. A growth warning uses the [separate growth evidence](../shared_tests/README.md). The blood fields use [the earlier estimates](../parent_levels/current.csv) with [reviewed values](../active_parent/decisions.csv) replacing them where available, including revisions to unknown. A blank is unknown. A projection uses 1 µM only when a qualified lower test is missing. No projection updates a decision.
