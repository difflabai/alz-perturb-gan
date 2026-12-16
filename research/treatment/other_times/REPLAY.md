# Reproduce the time comparison

We filed the [exploratory plan](https://github.com/difflabai/alz-perturb-gan/blob/1d16ec2b1a8cfd498be543e14f2825848ab44f50/research/treatment/other_times/PLAN.md), then the [numerical and precision amendment](https://github.com/difflabai/alz-perturb-gan/blob/de5efcd9636e9291166fd40681166696094fdb4e/research/treatment/other_times/AMENDMENT.md). We [committed the predictions](https://github.com/difflabai/alz-perturb-gan/blob/9f0389dd9649834e44fffb18c6743b41d46f5170/research/treatment/other_times/picks.csv) before comparing them to the held-out results. The 24-hour measurements were already public and had been analyzed previously. This is a retrospective check.

## Replay from one project

Use Python 3.11 with the [listed-drug environment](../repurpose/requirements.txt). The following commands run here. No downloads, GPU or model weights are needed to check the saved forecasts.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
sha256sum -c --quiet SHA256SUMS
sha256sum -c --quiet RANKS.sha256
python -B exposure.py
python -B transfer.py
python -B compare.py
python -B -m unittest test_times
```

Use `python -B combination.py` for the CPU model replay. [ParticleGAN 0.18.1](https://pypi.org/project/particlegan/0.18.1/) uses the [archived Alzheimer’s Unified v17 settings](../formulation.source.json) and [released trainer](../repurpose/release.py). The [earlier model replay](../repurpose/REPLAY.md) documents the checked CellGemma E4B and chemical forecasts. We reused those inputs. No new CellGemma inference. The website builds separately using the [shared report commands](../../PROTOCOL.md).

## Rebuild from the public archive

Follow the [original sample extraction](../individual_wells/REPLAY.md) for the metadata, pinned indices, file names and project paths. Use the three checkouts with the time comparison present. Set LUNG, BONE and NEURON to their repository roots, LINCS to the public metadata directory and TARCH to a separate writable directory. The cache is shared among the three studies. The extraction reads the original 978 landmark genes and checks the gene order, sample IDs and hashes of the two expression arrays. No patient identifiers are needed.

```sh
set -e
export LUNG BONE NEURON LINCS TARCH
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$TARCH"
cd "$LUNG/research/treatment/other_times"
python -B time_roster.py "$LINCS/instinfo_beta.txt" "$TARCH"
python -B fetch.py "$TARCH"
for repo in "$LUNG" "$BONE" "$NEURON"
do
    cd "$repo/research/treatment/other_times"
    python -B signals.py "$TARCH"
done
```

The default is to compare the results against the committed files. To regenerate a table use `--write` on its producer in a separate checkout. Preserve RANKS.sha256. Regenerating a different forecast is a new experiment.

## What counts as a match?

We used NPC cells and the [existing identity review](../available_peaks/material.csv). We averaged passing technical detections within well, wells within plate, then plates equally at each drug, time and level. We scored that average gene profile. It need not equal the mean of plate scores. A combined profile can meet the target even when every plate falls short on its own. The first plate is chosen by a fixed hash of its ID, independent of the result. It need not have been collected first.

* [Coverage](coverage.csv) includes exclusions. The [514 dose and time combinations](levels.csv.gz) cover all study groups. [491 matched a 24-hour result](matched.csv.gz). The smaller [comparison table](transfer.csv) uses listed medicines only. There is no rounding to a nearby level. The 10 µM model test further requires the original prediction inputs and verified family separation.
* We required a score strictly above the [24-hour threshold](cutoffs.csv). At the other times 4 of 73 solvent wells crossed the direct cutoff. An optional time-specific threshold uses the 90th percentile at 10 µM among at least 50 development compounds, with a floor of 0.05. Where available, we also subtracted the solvent profile on each plate with at least four control wells. Missing values stay blank. [Plate checks](plate_checks.csv) show availability, first versus remaining plates, agreement on every plate, growth warnings and alternative cutoffs.
* We used the [original lower estimate](../parent_levels/current.csv) of the free blood peak, then each [reviewed group](../what_changes/replay.py), the smallest positive lower estimate and half that amount. A zero or unknown lower limit cannot admit any positive level in that scenario. We selected the highest measured level in range and the highest at no more than half of it. We never combined times or two different blood studies to supply a pair. A free plasma peak does not establish exposure in a cell, tissue or at a particular time.
* Under any one of the reviewed estimates, 4 listed medicines had a reading in range and 0 had a pair at some time. Counts are unique across times. Outside the listed panel, 1 additional compound had a reading in range and 0 had a pair. Neither gene pattern cleared both levels in any selected pair. The wider group includes training compounds. See [all scenarios](limits.csv.gz), [in-range readings](in_range.csv) and [time-specific counts](available.csv). Each summary counts distinct drugs per time, with any qualifying scenario counted once. Columns for separate checks can refer to different scenarios. The overall result must be evaluated in one row of the scenario file.
* In [matched.csv.gz](matched.csv.gz), d uses measured disease profiles and p uses generated profiles. The h24 columns refer to the same concentration at 24 hours. A split requires two or more plates. The all-plate test requires every plate to exceed the cutoff. We kept the [growth rule](../wider_plates/README.md) at the same nearby levels. This is a separate assay. It cannot establish tolerability. Reusing a growth observation never supplies a new independent test.

## Evaluate the predictions

[Transfer](transfer.py) reports direct and generated hits, false alarms, misses, rank correlation and [continuous errors](errors.csv.gz). Each listed drug has equal weight in mean absolute error after averaging over its matching levels. A training average is available with at least one training medicine. A linear adjustment uses at least 24 development medicines. We trained on the same level group for 10 µM and lower concentrations. For results within the blood estimate we used the lower development levels. “All” is a descriptive check across levels. These groups overlap. An undefined estimate stays blank.

For the ten picks, the [development and test groups](cohort.csv) had 51 and 59 drugs from 47 and 53 chemical families. They share no family. The 16 inputs in [combination.py](combination.py) include chemistry, assay networks, other cell types, CellGemma, prior combinations and the new six-hour measurements. Solvent correction was missing for 18 development and 17 test drugs. Only for prediction we substituted the training mean, standardized and applied tanh. Regression used all development drugs. The proposal search fit its transformations on folds 0 to 2. Each search kept 24 of 64 starting weight vectors, compared them with new uniform and Gaussian draws and 24 learned proposals per checkpoint. We retained four on fold 3, one on fold 4 and used 1,200 steps as primary. See [training logs](fit.csv), [all proposals](proposals.csv.gz) and [weights](weights.csv). We swapped all five generated inputs for measured versions at the same weights on the transformed scale.

[Comparison](compare.py) checks the locked picks and gives the mean direct 24-hour score equal priority across methods. The primary statistic subtracts the best control from the weaker of two completed final runs, reselecting the best control and reranking all methods in each of 5,000 paired family resamples. A duplicated family contributes its members with multiplicity. We omit draws below ten drugs. Exact ties follow the drug ID. For a constant prediction, the all-drug mean is the expected score of uniform selection. The fixed first ten are only a deterministic tie illustration. Average precision stays undefined when there are no positives. The secondary original score uses the earlier profile summary.

[Methods](methods.csv) · [Individual picks](selections.csv.gz) · [Comparisons](contrasts.csv.gz) · [Decision](decision.csv). This exploratory comparison cannot promote a method on patient outcomes. The decision flag requires both completed runs and a positive lower bound against all controls. A failed fit or an underpowered design remains visible.
