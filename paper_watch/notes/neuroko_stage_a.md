# Repeatability of neuronal target shifts in the NeuroKO pilot

The first 10,000 cells per group yielded no eligible panel in any of the three development folds. The preset rule required at least four eligible targets in each fold before a generator comparison could proceed. This run stopped at panel selection. The reserved neuronal group's expression (Screen1_0) was excluded throughout. [Per-target results](neuroko_stage_a_panels.json)

| Held-out development group | Targets with ≥100 cells in each training group | Target RNA below INT in both | Best training shift cosine | Targets above their wrong-target 95th percentile | Eligible targets |
| --- | ---: | ---: | ---: | ---: | ---: |
| Screen1_1 | 9 | 5 | 0.185 | 0 | 0 |
| Screen1_3 | 10 | 4 | 0.094 | 0 | 0 |
| Screen1_4 | 7 | 4 | 0.122 | 0 | 0 |

Each comparison uses two training replicates. The per-target statistic is the cosine between the two replicate-specific target-minus-intergenic-control mean shifts on the 512 highest-variance training genes. To qualify, the cosine must reach 0.20, exceed that target's 95th percentile against other targets, and accompany lower target RNA than the intergenic control in both training replicates. Feature selection and within-condition subsampling use only the relevant training information. Every target missed both cosine criteria, including targets with lower RNA in both groups.

Two exploratory repeats changed only the cell-sampling seed. With seed 1 the best cosines across the three folds were 0.098, 0.123 and 0.037. With seed 2 they were 0.195, 0.096 and 0.141. Both repeats produced empty panels in all three folds. They reuse the same three biological replicates. To reproduce them, pass `--seed 1` or `--seed 2` and a separate output directory.

The estimate applies to the specified window and feature space. The public full-release annotation inventory gives 207, 135 and 134 targets with at least 100 cells in the corresponding pairs of development groups. Those counts describe the scope for a wider study. Measuring repeatability there requires evaluating expression on a separately specified window. The empty pilot panels yield no scores for the empirical, mean-shift, Gaussian, INT-only, wrong-target or ParticleGAN arms.

## Reproduce the pilot

With the original neuronal H5AD, run the following from the repository root.

```bash
OPENBLAS_NUM_THREADS=1 python paper_watch/scripts/neuroko_reproducible_panel.py \
  --data /path/to/release --window-cells 10000 --seed 0 --out runs/neuroko-stage-a
```

The same command accepts the saved pilot H5AD with `--preextracted-window` and its directory as `--data`. The analyzed extract has SHA-256 `40d5b6ad8dc36b2f0acf2c5cb6e7b6cbfc4c3c697e1a5fc668848f701672bd3f`. Its four source intervals are recorded in the original pilot receipt. The release inventory used for the coverage counts has SHA-256 `97137bf6e42ce9903ec03fd0ec68f9343178e1bf4c545d16b469481f2bd73398`. [Pilot receipt](neuroko_pilot_summary.json) · [Public NeuroKO release](https://zenodo.org/records/23260389)
