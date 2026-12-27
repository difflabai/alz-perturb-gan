# Paper watch — test conversions

This directory holds the ALZ Perturb GAN **paper watch** test
conversions. The watch scans new Alzheimer's research (bioRxiv/medRxiv,
arXiv, PubMed, dataset hubs) on a Mon/Wed/Fri cadence. Prioritize papers
by the treatment decision their evidence could change. Look for measured
intervention effects, preservation of function, realistic exposure, and
adverse effects. An observational dataset can help identify a population or
mechanism. A screen with repeat measurements can test whether a shortlist is
worth sending to a lab. [ALZ program goal](../AGENTS.md) · [Open decisions](../STATUS.md#treatment-research)

Top-ranked finds are converted here into small CPU tests — one PR per
find, research-note style, **nothing merged by the watch**. For a drug
screen, audit the measurement, controls and replication before fitting a
model. For the existing distribution-modeling experiments, the harness
uses the released ParticleGAN EMPF API with small CPU-specific network
and optimizer settings. Refinements inside a 10-iteration loop may touch data handling,
conditioning, splits, and readouts — never the GAN. Minimum control
arms: a mean/linear baseline and a shuffled-label/condition arm.
"Proven" means the effect holds across ≥3 seeds with a clear margin
over every control on held-out data; after 10 unproven iterations the
PR ships as an honest negative/partial with the full log.

## Layout

- `alztest/` — shared harness (conditional ParticleGAN wrapper,
  distribution metrics, baselines) and dataset loaders. Loaders raise
  `DataUnavailable` with a precise reason, so tests **skip cleanly**
  when the data is not present.
- `tests/` — one test module per find.
- `notes/` — one iteration log per find (every round, with numbers).
- `scripts/run_once.py` — run one seed of one test module and print
  JSON margins: `python3 scripts/run_once.py <test_module> <seed> <steps>`

## Running locally

Use an isolated Python 3.11 environment from the repository root. The
paper-watch harness uses ParticleGAN 0.19.0 with its existing explicit recipes.
Use the [archived requirements](https://github.com/difflabai/alz-perturb-gan/blob/3ae72b89de2324680a11a571b43c7f817a589a50/paper_watch/requirements.txt) for the earlier 0.10.0 experiments.

```sh
python -m pip install -r paper_watch/requirements.txt
python -m pytest paper_watch/tests/test_harness.py
```

The harness tests also check the statistics helpers: the unbiased energy
distance, train-only PCA, donor-grouped permutation p-values and donor
bootstrap intervals. The revised SEA-AD lipid–lysosome and resilience
readouts score equal cell counts per donor and report these p-values and
intervals. The [three-seed regional rerun](notes/seaad_donor_inference.md) records the original-cohort results.
Historical PsychAD and NeuroKO energy-distance scores use the V-statistic.

The regular repository suite discovers `tests/`. The data-dependent
experiments under `paper_watch/tests/` are opt-in. Their scientific
thresholds can fail when the model falls short of the research target.
For a single-seed diagnostic, run `scripts/run_once.py` from
`paper_watch/`, using the module name without the `.py` suffix.

For a paired comparison on CPU, wrap construction **and** training of each
arm in its own `with alztest.harness.seeded_cpu_rng(seed):` block, with the
same seed passed to the trainer. The recipe draws its initial prior from
PyTorch's ambient CPU RNG. Repeating only the trainer seed leaves the two
prior tables different. The context restores the caller's RNG afterward.

## Data

Datasets are NOT in git. Tests look in `paper_watch/data/` (or env
overrides such as `PSYCHAD_H5AD`); see `alztest/data.py` for the exact
expected files per loader. SEA-AD multiregion files come from the
public `allen-brain-cell-atlas` bucket (Allen Brain Cell Atlas).

## Review notes

The [December 2026 review](notes/december_2026_review.md) covers cycles 19–26.
It distinguishes the two GSE289721 questions and records both PIANO iterations,
including the assertions that remained unmet.

## Integrated experiments

| Experiment | Recorded finding |
|---|---|
| [Chemical-family drug ranking and retest selection](drug_screen/README.md) | The neural network found one repeat tau-plus-viability hit in 50 structure-only picks. A first lab measurement improved retest selection. An independent human-neuron screen flagged toxicity for the measured hit berberine. |
| [GSE289721 microglia shift transfer](notes/gse289721_library_transfer.md) | A target-matched mean shift beats zero in two of four individual library holdouts. Zero shift wins all four when the entire experimental run is held out |
| [SEA-AD cross-region ordering](notes/seaad_vulnerability_readout.md) | EMPF ranked above the Gaussian on two of three reruns. The type-permutation p-values were 0.0105, 0.2079 and 0.0015 |
| [Lipid–lysosome microglia readout](notes/seaad_ll_microglia_readout.md) | The centroid and Gaussian exceeded EMPF on all three donor-held-out splits. The default gene panel lacks both complete modules |
| [Cognition at matched pathology](notes/seaad_resilience_contrast.md) | The 3-fit ensemble had AUROC 0.557–0.594 in 23 distinct donors. All three donor-bootstrap intervals included 0.50 |
| [PsychAD cross-disorder specificity](notes/psychad_cross_disorder.md) | Mean shift and empirical donor sampling beat the 300-step EMPF fit on held-out disease specificity and distribution fit |
| [PsychAD lipid and lysosome programs](notes/psychad_program_readout.md) | With the configuration chosen on training donors, mean shift and empirical sampling matched the held-out program correlation better than EMPF in an exploratory three-split readout. Energy distance differences were within donor uncertainty |
| [Lysosome–DAM donor comparison](notes/lysodam_seaad_donor_design.md) | The corrected SEA-AD study could not resolve a centroid or covariance advantage across 29 evaluation donors. In [PsychAD](notes/lysodam_psychad_design.md), centroid distance tracked coupling better on all three draws. |
| [Perez untreated BIN1 genotype](notes/perez_alcantara_genotype.md#measured-three-gene-results) | EMPF recovered the shift direction in three donor splits. Same-dosage empirical sampling had lower energy distance in all six seed–dosage comparisons. |

## NeuroKO

The [versioned NeuroKO release](https://zenodo.org/records/23260389) includes
processed neuronal and astrocyte count matrices. The [NeuroKO evaluation](notes/neuroko_revival.md)
documents the release audit and the grouped perturbation tests that follow
closed PR #10.

Download either 40,000-update v12 checkpoint and generate a sample on CPU in the model card’s quickstart. It also covers GPU rescoring and replaying both seeds. [Model card](notes/neuroko_v12_40k_model_card.md) · [Public weights and checksums](https://github.com/difflabai/alz-perturb-gan/releases/tag/neuroko-v12-40k)

Across three neuronal development folds, the 10,000-cell windows yielded zero targets with shifts meeting the reproducibility rule. The panel selection stopped before training. [Stage A results](notes/neuroko_stage_a.md)

### NeuroKO GPU comparison

Run from the repository root in Bash on Linux with Python 3.11, Git, curl and an NVIDIA GPU. The reference runs used an RTX A6000, a CUDA 13.0-compatible driver and PyTorch 2.14.1+cu130. Allow space for both H5ADs (13.78 GB total), the CUDA environment and the checkout. The two release wheels below use a shared Python environment and separate import directories. The top-level project's ParticleGAN pin is for a different experiment.

```bash
python3.11 -m venv .venv-neuroko
source .venv-neuroko/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cu130
python -m pip install 'numpy==1.26.4' 'scipy==1.17.1' 'pandas==2.3.3' \
  'h5py==3.16.0' 'anndata==0.12.7' 'pytest>=8,<10'
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'

data=paper_watch/data/neuroko
for version in 0.10.0 0.11.1; do
  python -m pip install --no-deps --target "$data/wheels/$version" "particlegan==$version"
done
python paper_watch/scripts/fetch_neuroko.py --out "$data"
```

The fetcher resumes interrupted transfers and verifies each original H5AD against its Zenodo byte count and MD5. Keep the filenames `iNeurons.h5ad` and `iAstrocytes.h5ad`. The benchmark reads the first 10,000 cells per group for a 60,000-cell pilot. Both files determine the shared target panel. [Versioned NeuroKO data](https://zenodo.org/records/23260389)

The following function uses one GPU and runs the two releases sequentially. Keep these commands in the same Bash session. On a machine with multiple GPUs, set `CUDA_VISIBLE_DEVICES` to the desired device before starting.

```bash
run_neuroko_pair() {
  local version recipe rate
  for version in 0.10.0 0.11.1; do
    case "$version" in
      0.10.0) recipe=empf; rate=0.005 ;;
      0.11.1) recipe=unified_v11; rate=0.028 ;;
    esac
    PYTHONPATH="$data/wheels/$version" python -c \
      'import sys; from importlib.metadata import version; assert version("particlegan") == sys.argv[1]' "$version" || return 1
    PYTHONPATH="$data/wheels/$version" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
      python -m paper_watch.alztest.neuroko_duration \
        --data "$data" --window-cells 10000 --device cuda:0 --group Screen1_0 --seed 1 \
        --recipe "$recipe" --rate "$rate" --checkpoints "$@" \
        --out "$data/results/$recipe.json" --state-file "$data/results/$recipe.pt" || return 1
  done
}
run_neuroko_pair 300
```

A successful smoke run writes one JSON and one trainer checkpoint per recipe in `paper_watch/data/neuroko/results/`. Check that both receipts report CUDA, the same fit and held-out cell counts, batch size 64, 64 particles, latent dimension 16 and a completed 300-update score. Our reference scores were about **1.470 for EMPF** and **1.742 for tuned Unified v11**. Hardware and numerical differences can affect later scores.

```bash
run_neuroko_pair 300 1200 2400 3600 {4000..40000..1000}
```

Use the long command again after an interruption. It resumes each arm from its saved trainer state. Compare `mean_energy_distance` in the final checkpoint (lower is better), each target's `spread_ratio` (1 matches the observed spread), and `effective_rank`. Report the seed and neuronal holdout with the results. [Reference runs and comparison](notes/neuroko_particlegan_0111_gpu_lr.md)

The 1,200-update hyperparameter study includes matched-capacity EMPF and a three-seed held-out comparison. [Results and reproduction commands](notes/neuroko_cuda_tuning_1200.md)

The fixed-network formulation comparison also pins the particle table, batch size and evaluation draws. Its two-GPU reproduction command covers the released Unified v11 recipe with tuned transport settings, same-wheel EMPF and historical EMPF. [1,200-update formulation comparison](notes/neuroko_formulation_1200.md)

The ParticleGAN 0.12.0 comparison tunes the generator, critic and particle rates and the transport settings on three training groups. It compares the frozen choice with same-wheel v11, v11 from 0.11.1, and EMPF on twelve paired seeds. [v12 benchmark and two-GPU reproduction](notes/neuroko_v12_1200.md)

A fixed-learning-rate follow-up compared two v12 finalists and matched controls at 1,200 updates. On 16 paired seeds the training-selected v12 scored 1.3665, matched v11 scored 1.3584 and matched EMPF scored 1.3531 (lower is better). [Full comparison and reproduction commands](notes/neuroko_v12_refinement.md)

#### Copy-paste prompt for v12 versus the original v11 and EMPF releases

> Clone `https://github.com/difflabai/alz-perturb-gan` on branch `paper-watch/neuroko-revival` and record the commit. Follow the NeuroKO GPU setup in `paper_watch/README.md` to fetch and verify the public data and install the 0.10.0, 0.11.1 and 0.12.0 wheels in separate directories. Run the command below on two CUDA GPUs. Compare all five configurations at 1,200 updates with fixed learning rates. Report the four-target mean energy for each seed cohort, and how often v12 beat each original release at shared settings and at its independently tuned settings.

```bash
data=paper_watch/data/neuroko
python -m pip install --no-deps --target "$data/wheels/0.12.0" 'particlegan==0.12.0'
python paper_watch/scripts/neuroko_rate_noise.py --study original-v11-critic --stage compare-published-rates \
  --data "$data" --window-cells 10000 --wheels "$data/wheels" --output "$data/calibrated-original-releases"
```

This command reads the published calibration and computes the fits directly. The tuned controls had the lowest first-cohort mean among seven original v11 configurations and eight original EMPF configurations. In the output directory, `comparison_protocol.json` records the settings and `first_comparison.json` and `second_comparison.json` contain the paired scores for seeds 22–24 and 251–253. All six seeds use the same three development groups. [Control selection and scores](notes/neuroko_original_control_selection.json) · [Original-release results](notes/neuroko_v12_refinement.md#comparisons-with-the-original-releases)

#### Check whether v12 closes the gap by 3,600 updates

> Use the same checkout, data and three wheels as the original-release comparison above. Run all five configurations on both GPUs using the command below. Compare mean energy distance, generated-to-observed spread and effective covariance rank at 1,200, 2,400 and 3,600 updates, separately for training seeds 22 and 251. Lower energy is better. Each curve must reproduce its published 1,200-update energy. Report v12 against the rate-matched original controls and the independently tuned original controls.

```bash
python paper_watch/scripts/neuroko_convergence.py --data "$data" --window-cells 10000 \
  --wheels "$data/wheels" --output "$data/v12-convergence-3600"
```

The script checks the learning rates at every optimizer step, runs all three development groups, and writes the full comparison to `comparison.json` in the output directory. The 3,600-update endpoint is fixed before training. To run the same five configurations on six fresh seeds, add `--fresh` and use a separate output directory such as `"$data/v12-convergence-3600/fresh-838-843"`. This produces 18 paired group–seed comparisons and reports the mean difference against each original control at 3,600 updates.

To isolate the optimizer, compare v12 and v11 inside release 0.12.0. The following command reuses the pilot v12 fits and trains six matched v11 fits. For the six-seed replication, set the source to `"$data/v12-convergence-3600/fresh-838-843"` and choose a separate output directory. Run the replication whatever the pilot ranking. Both comparisons check the resolved wheel settings and pair the cells, initialization and minibatches at all three checkpoints.

```bash
python paper_watch/scripts/neuroko_convergence.py --same-wheel-from "$data/v12-convergence-3600" \
  --data "$data" --window-cells 10000 --wheels "$data/wheels" --output "$data/v12-optimizer-3600/pilot"
```

To give matched original EMPF the same optimizer smoothing (0.0061) as v12 and original v11, run the command below. It trains six EMPF fits, reuses the other four configurations, and verifies the pilot’s published 1,200-update energies and input fingerprints. The primary endpoint is the four-target mean energy distance at 3,600 updates. To repeat the comparison on the six fresh seeds, use the completed `fresh-838-843` source directory and a separate output.

```bash
python paper_watch/scripts/neuroko_convergence.py --shared-smoothing-from "$data/v12-convergence-3600" \
  --data "$data" --window-cells 10000 --wheels "$data/wheels" --output "$data/v12-smoothing-3600/pilot"
```

To compare at EMPF’s native smoothing instead, use `--matched-smoothing 0.001` and a separate output directory. This trains v12 and original v11 at 0.001 and reuses original EMPF and the independently tuned controls.

```bash
python paper_watch/scripts/neuroko_convergence.py --shared-smoothing-from "$data/v12-convergence-3600" \
  --matched-smoothing 0.001 --data "$data" --window-cells 10000 --wheels "$data/wheels" \
  --output "$data/v12-smoothing-0.001-3600/pilot"
```

In the completed two-seed, three-group pilot, v12 had the lowest 3,600-update mean energy among the matched releases at each smoothing value. V12 scored 0.93547 at 0.001 and 0.93564 at 0.0061. Independently tuned original v11 averaged 0.93140. [All six paired results and both five-way means](notes/neuroko_v12_reciprocal_smoothing_3600.json)

Once the six-seed original-release comparison finishes, use its results to decide whether to evaluate Screen1_0. The command verifies the 90 training records and checks that v12 beat every control on mean energy distance at 3,600 updates. If it did, all five configurations train on the three development groups and score Screen1_0 using seeds 844–859. The report includes each target and a paired 95% interval across training seeds for each comparison.

```bash
python paper_watch/scripts/neuroko_convergence.py --confirm-from "$data/v12-convergence-3600/fresh-838-843" \
  --data "$data" --window-cells 10000 --wheels "$data/wheels" --output "$data/v12-convergence-3600/heldout-844-859"
```

To test the same holdout at shared smoothing, pass the completed matched-smoothing replication as well. V12 must beat all four controls in that replication to qualify. Use the same output directory so the two comparisons can reuse the 64 identical fits across the 16 holdout seeds. The matched-smoothing decision and results are in its `smoothing-0.0061/` subdirectory.

```bash
python paper_watch/scripts/neuroko_convergence.py --confirm-from "$data/v12-convergence-3600/fresh-838-843" \
  --smoothing-replication "$data/v12-smoothing-3600/fresh-838-843" --data "$data" --window-cells 10000 \
  --wheels "$data/wheels" --output "$data/v12-convergence-3600/heldout-844-859"
```

The six-seed 3,600-update replication is complete. At shared smoothing 0.0061, v12 averaged **0.93671**, matched v11 **0.94595**, matched EMPF **0.96530**, independently tuned v11 **0.93298** and tuned EMPF **0.97948**. V12 beat matched EMPF on all six seed means. Tuned v11 led overall, and both qualification commands recorded that the Screen1_0 comparison did not qualify. [All six shared-smoothing seeds](notes/neuroko_v12_shared_smoothing_3600_fresh.json) · [Release-native comparison and decision](notes/neuroko_v12_convergence_3600_fresh.json)

#### Follow v12 and the four original controls to 40,000 updates

> Clone `https://github.com/difflabai/alz-perturb-gan` on branch `paper-watch/neuroko-revival` and record the commit. Follow the NeuroKO setup in `paper_watch/README.md` to verify both H5ADs and install ParticleGAN 0.10.0, 0.11.1 and 0.12.0 in separate directories. Use two CUDA GPUs. Run the original-release pilot through 3,600 updates, then both shared-smoothing pilots at 0.0061 and 0.001. Run the original-release 40,000-update comparison once, then both shared-smoothing 40,000-update commands with their corresponding pilots. Keep the network and the frozen generator, critic and particle learning rates fixed. Compare v12 with matched original v11, matched original EMPF and each independently tuned control. At each smoothing value, show both Screen1_1 seeds (22 and 251) and their mean at 1,200, 3,600 and 40,000 updates. Report mean energy over the final 10,000 updates, endpoint covariance rank and spread, and training time. Use `--report-completed` to read the verified per-fit results.

```bash
python paper_watch/scripts/neuroko_convergence.py --forty-thousand --data "$data" --window-cells 10000 \
  --wheels "$data/wheels" --output "$data/v12-convergence-40000"
```

The v12 generator, critic and particles use fixed learning rates of 0.014, 0.0049 and 0.0406. The released recipe sets both floors of its `cosine` schedule to 1.0, so the rates stay flat. The runner stops if a parameter group's learning rate changes at any optimizer step. The calibrated run uses latent sampling noise 0.15, prior penalty 0.1, hollow self-coupling and relativistic weight 2. All five configurations use the same network, 64 learned 16-dimensional particles and batch size 64. [Frozen configurations and per-step checks on both GPUs](notes/neuroko_v12_convergence_40000.json)

The run scores every 1,200 updates and again at 40,000. It checks each arm against its published 1,200-, 2,400- and 3,600-update scores and minibatch fingerprints. The last interval is 400 updates. The late-training mean uses linear interpolation between checkpoints to account for the shorter interval. [40,000-update results and training curves](notes/neuroko_v12_refinement.md#comparing-the-formulations-at-40000-updates) · [Observed cell ranks by group and target](notes/neuroko_v12_tuned_empf_geometry.json)

Once the two 40,000-update v12 fits have finished, use them to compare the v12 and v11 optimizers in release 0.12.0 on the same hardware, initialization and batches. This command trains two additional v11 fits and checks both optimizers against their published 3,600-update trajectories. The report includes the 40,000-update endpoint for each seed and the average energy over the final 10,000 updates.

```bash
python paper_watch/scripts/neuroko_convergence.py --same-wheel-from "$data/v12-convergence-40000" \
  --data "$data" --window-cells 10000 --wheels "$data/wheels" --output "$data/v12-optimizer-40000"
```

To compare the original releases through 40,000 at shared smoothing of 0.0061, use the original long run and the 3,600-update shared-smoothing pilot above. The command trains two additional original EMPF fits, reuses the other four configurations, and checks all five trajectories against their shorter runs. It reports both seeds at the endpoint and their time-weighted mean over the final 10,000 updates.

```bash
python paper_watch/scripts/neuroko_convergence.py --shared-smoothing-from "$data/v12-convergence-40000" \
  --smoothing-pilot "$data/v12-smoothing-3600/pilot" --data "$data" --window-cells 10000 \
  --wheels "$data/wheels" --output "$data/v12-smoothing-40000"
```

On both Screen1_1 seeds, v12 finished below all four original controls at 40,000 updates. Mean energy was **1.15122** for v12, **1.20192** for matched original v11, **1.20712** for matched original EMPF, **1.21361** for independently tuned v11 and **1.22364** for independently tuned EMPF. Each fit used constant learning rates throughout. [Five-way results, target scores and training times](notes/neuroko_v12_shared_smoothing_40000.json) · [Energy and diversity curves for the matched releases](notes/neuroko_v12_matched_originals_40000.png)

To repeat the 40,000-update comparison at EMPF’s native smoothing of **0.001**, run the 0.001 pilot above and use its directory below. This trains v12 and original v11 on each of the same two seeds, reuses original EMPF and the two tuned controls, and verifies the first three checkpoints against the 0.001 pilot. In each output directory, `comparison.json` contains the two-seed endpoint means and the mean energy over updates 30,000–40,000.

```bash
python paper_watch/scripts/neuroko_convergence.py --shared-smoothing-from "$data/v12-convergence-40000" \
  --matched-smoothing 0.001 --smoothing-pilot "$data/v12-smoothing-0.001-3600/pilot" \
  --data "$data" --window-cells 10000 --wheels "$data/wheels" --output "$data/v12-smoothing-0.001-40000"
```

On the two completed v12 seeds, smoothing 0.001 gave a lower mean energy at 40,000 (1.13787 versus 1.15122 at 0.0061). Smoothing 0.0061 gave a lower mean across the final 10,000 updates on both seeds and an endpoint covariance rank closer to the observed 18.23 (16.55 versus 11.78). [Per-seed smoothing comparison](notes/neuroko_v12_smoothing_sensitivity_40000.json)

Append `--report-completed` to a convergence command to inspect its finished group–seed pairs during or after training. It reads and verifies the saved fits and prints JSON. Each pair includes checkpoint energies, per-target endpoint scores, fixed learning rates, optimizer step counts and training time in seconds on the recorded GPU. For 40,000-update runs it also reports the time-weighted late mean for each fit. The overall means appear once all planned pairs are available.

#### Copy-paste prompt for the stronger-prior v12 comparison

> Clone `https://github.com/difflabai/alz-perturb-gan` on branch `paper-watch/neuroko-revival` and record the commit. Follow the NeuroKO GPU setup in `paper_watch/README.md`, including the data checksums, and install the pinned 0.12.0 wheel as shown in `paper_watch/notes/neuroko_v12_1200.md`. Use both GPUs. Run the “Prior penalty at latent noise 0.15” command in `paper_watch/notes/neuroko_v12_refinement.md`. Compare v12, v11 and EMPF at 1,200 updates with 64 particles, 16 latent dimensions, batch size 64, noise 0.15 and native prior penalty weight 0.1 for all three. Keep the generator LR at 0.014, critic LR at 0.021 and particle LR at 0.0406. Verify the flat learning rates and paired input hashes. Report the four-target mean energy, paired wins, spread ratio and fit time against the matched and tuned controls. Report the screening and independent training results separately. Run the biological holdout with `--stage confirm` if the selection qualifies.

The stronger-prior v12 led the screen, then scored 0.9481 on fresh training seeds against 0.9393 for matched EMPF. All matched runs used constant learning rates. Append `--stage compare-releases` to the prior-weight command to repeat the fresh-seed comparison with the original 0.10.0 EMPF and 0.11.1 v11 wheels. [Fresh-seed results and release comparison](notes/neuroko_v12_refinement.md#prior-penalty-at-latent-noise-015)

To continue the search from the same checkout, run the `--study prior-interaction` command. It compares both latent noise levels and prior weights under each of the two fixed learning-rate settings on the same training folds. [Eight configurations and the qualification rule](notes/neuroko_v12_refinement.md#separating-the-effects-of-latent-noise-and-role-rates)

In that comparison the stronger prior helped v12 at noise 0.15 under both rate settings. The next training command, `--study strong-prior-noise`, tests noise 0.25 against matched controls. A separate replay measures how much of the earlier improvement came from training with more noise and how much came from sampling the trained generator with more noise. [Higher-noise comparison](notes/neuroko_v12_refinement.md#increasing-noise-with-the-stronger-prior) · [Training and sampling replay](notes/neuroko_v12_refinement.md#separating-training-noise-from-sampling-noise)

The `--study critic-motion` command tests a fixed critic LR of 0.0035 while keeping generator and particle rates at 0.014 and 0.0406. This rate comes from measuring the change in each critic's scores at the same starting rate. All three formulations receive the reduced critic rate in the matched comparison. [Critic measurements and two-GPU reproduction commands](notes/neuroko_v12_refinement.md#calibrating-the-critic-learning-rate-from-its-measured-updates)

Two earlier replication commands compare the formulations at fixed rates of 0.020, 0.042 and 0.0203, then at EMPF’s tuned rates of 0.020, 0.030 and 0.058. [Paired results and commands](notes/neuroko_v12_refinement.md#replicated-comparison-of-learning-rates-and-latent-noise)

#### Copy-paste prompt for the 1,200-update formulation comparison

> Clone `https://github.com/difflabai/alz-perturb-gan` on branch `paper-watch/neuroko-revival` and record the commit. Follow the NeuroKO GPU setup in `paper_watch/README.md`, then the two-GPU commands in `paper_watch/notes/neuroko_formulation_1200.md`. Compare Unified v11 and EMPF after exactly 1,200 updates on the fixed network, 64 particles, 16 latent dimensions and batch size 64. Verify each pair’s initialization, data and minibatch hashes. Report lower-is-better held-out energy per seed, the paired mean difference, the spread ratio and timing. Identify the release and the actual generator, critic and particle learning rates for every arm.

#### Copy-paste prompt for the 40,000-update comparison

> Reproduce the NeuroKO GPU comparison. Clone https://github.com/difflabai/alz-perturb-gan on branch `paper-watch/neuroko-revival`, record the commit, and follow “NeuroKO GPU comparison” in `paper_watch/README.md`. Set up Python 3.11 and CUDA PyTorch, then download and checksum both NeuroKO H5ADs from Zenodo record 23260389. Run the matched seed-1 neuronal holdout (`Screen1_0`) with 0.10.0 EMPF at 0.005 and 0.11.1 Unified v11 at 0.028. Verify both 300-update smoke runs use CUDA and the same cells. Resume both to 40,000 updates. Save the receipts and checkpoints, then report which model has lower held-out energy distance, how many targets it wins, and how its spread compares with the observed cells.

## Blocked finds

The panAD and GNPC conversions are still waiting for data access. [Blocked finds](notes/blocked_finds.md)
records each access blocker, the defects in the closed designs, and what
a revival would need.

### HypoAD hypothalamic microglia

Across three overlapping splits of 13 usable donors, the historical single-fit
deviation averaged 0.625 AUROC, the three-fit ensemble 0.597 and the DAM program
0.667. The historical gene screen used all donors. The corrected workflow fits the
feature basis on training controls and reports donor-level uncertainty.
[HypoAD results and reproduction](notes/hypoad_microglia_readout.md)
