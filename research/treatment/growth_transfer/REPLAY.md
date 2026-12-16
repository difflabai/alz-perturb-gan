# Replay the held growth comparisons

## With the tracked results

From this directory in any one project, Python 3.11 with NumPy 1.26.4, pandas 1.5.3 and scikit-learn 1.4.2 suffices for the scoring. Use the project's usual dependencies including pandoc for the site. No model fitting, network or GPU is required here.

```sh
set -e
sha256sum -c TRAINING.sha256
python -B register.py --check
python -B assess_transfer.py --check
python -B impact.py --check
python -B sensitivity.py --check
python -B -m unittest test_transfer
python -B ../../build.py --check
python -B ../../test_charts.py
```

[freeze.json](freeze.json) pins the files used to choose the lists. Review [the declared plan](PLAN.md), [model choices](MODELS.md) and [numerical failures](NUMERICS.md). A positive in the two registered rounds means an **external growth warning**. In contrast, [followups.csv](followups.csv) looks for evidence at the levels already proposed for a gene experiment. Neither calculation replaces an original drug result.

## From raw archives and existing representations

Set LUNG, BONE and NEURON to the absolute repository paths. Set PRISM and CACHE as in the [growth panel replay](../growth_panels/REPLAY.md). Use a **separate writable folder** NCI2 containing its three unmodified NCI downloads. The expanded extraction writes a different set of partial tables. Also put [GDSC1](https://cmp.cog.sanger.ac.uk/download/GDSC1_public_raw_data_27Oct23.zip), [GDSC2](https://cmp.cog.sanger.ac.uk/download/GDSC2_public_raw_data_27Oct23.zip) and the [8.5 structure file](https://cog.sanger.ac.uk/cmp/download/screened_compounds_rel_8.5_inchi.csv) under their original names in PRISM. Hashes are in [sanger.py](sanger.py). Follow the [pretrained representations replay](https://github.com/difflabai/copd-perturb-gan/blob/d94015db8be3ca81db437e7525c06a8b3c14fc02/research/treatment/mechanisms/REPLAY.md) for BRIDGE and TARGETS. Keep the tracked CellGemma states. The models check their hashes as well as the chemical arrays.

We used the above Python packages, SciPy 1.16.0, RDKit 2025.09.6, PyTorch 2.14.1+cu130 and ParticleGAN 0.18.1. Use the CPU. Numeric replay of the generator may vary across hardware or math libraries. A different fit is a new experiment.

```sh
set -e
export LUNG BONE NEURON PRISM NCI2 CACHE TARGETS BRIDGE
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$LUNG/research/treatment/growth_transfer"
python -B -c 'import families, pathlib; assert families.families().to_csv(index=False) == pathlib.Path("families.csv").read_text()'
python -B recover_nci.py "$NCI2"
python -B assemble.py "$NCI2" "$PRISM" "$CACHE" --check
python -B sanger.py "$PRISM" --check
sha256sum -c TRAINING.sha256
export MKL_CBWR=COMPATIBLE
python -B model.py --check
python -B diagnose.py --check
for n in 25 50 75 100
do
    for seed in 22 251
    do
        python -B decide.py --run "$n" --seed "$seed" --check
    done
done
python -B decide.py --check
python -B register.py --check
unset MKL_CBWR
python -B sanger.py "$PRISM" --outcomes --check
for repo in "$LUNG" "$BONE" "$NEURON"
do
    cd "$repo/research/treatment/growth_transfer"
    python -B assess_transfer.py --collect --check
    python -B sensitivity.py --check
    python -B impact.py --check
done
```

## What was measured

* **Input coverage.** Of 593 listed medicines, 516 had original representations. We included all 593 in the chemical exclusion and removed an additional nine relatives from development. Only 175 listed and 262 development compounds had usable PRISM features. The older studies contributed matches for 104 listed medicines. The main Sanger comparison covered 34. Predictions outside those overlaps remain untested. Public pretraining could include related data.
* **Sanger.** Using [the raw data guide](https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/GDSC_Raw_Data_Description.pdf), we read 5,976,183 and 15,069,449 rows. Ignore auxiliary DMSO annotations before checking unique positions. Drop all ambiguous positions, including 2,968 linked treatment rows in the second series. Use at least three blanks and six solvent controls per plate. NC-1 can have no drug identifier or ID 4000, always without concentration. Subtract the median blank from the median treatment and solvent values before dividing. Keep the assay, duration and drug identifier separate. Collapse plates by the median in each unique Sanger model, then take the median across models. Require at least 100 models. No Sanger results entered training. Plates and cell lines do not count as patients.
* **Controls.** The Sanger 2 solvent screen covered 39 exact parents at one or more concentrations before the PRISM match. We kept six exact structures without an identifier and one with a conflicting ID out of the main analysis. [Other controls](other_controls.csv) includes 18 aligned solvent rows without a parent ID (two warnings) and five with a different ID (none). A different reference, NC-0, changed [one of 192 classifications](paired_controls.csv). It is the only available comparison for the first series. The two experiments also differ in assay, duration and cell coverage.
* **Additional checks.** We kept the original drug choices in the registered rounds. Refiltering the predictions by estimated blood peak, requiring closer levels and evaluating the existing gene plans are secondary analyses. In [scores.csv](scores.csv), `hits_in_range` counts original picks that also met the restriction. Rows marked `within` and `all_references` instead rerank eligible tests. A row marked `all_references` uses the minimum across available free estimates. [Nearby results](nearby.csv) omit groups with fewer than ten drugs or no warnings. The latter excludes 25 comparisons on 18 medicines at Sanger within the blood range and a factor of 1.1. Missing growth data, active exposure and function remain separate questions.
