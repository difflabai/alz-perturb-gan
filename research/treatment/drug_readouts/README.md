# Which drugs passed the repeat tests in nerve cells?

**Losmapimod met the cell-count targets in all three later runs.** The first measured test found it and one more repeat result. Each combined model found only losmapimod in five picks.

![Two repeatable results using the first measured test, one with either model combination and none with the gene score alone.](../../../docs/drug-readouts.svg)

We found six repeatable responses among 105 compounds. Two more compounds had too few runs to decide. Using the weakest of six measured results in the first run found both losmapimod and medroxyprogesterone acetate. The latter passed in two of three later runs.

Both model combinations picked losmapimod. The version using ParticleGAN ranked it third and medroxyprogesterone acetate 76th. The combinations shared four of five picks. Both found a second repeatable result with ten picks, while the first measurement found three. The model that used generated cells had average precision of 0.157, compared with 0.546 for the first measured run. The paired 95% interval for the difference was −0.711 to +0.006.

Requiring at least one nearby drug RNA measurement reduced coverage to 87 compounds, including four repeatable responses. The first test and both combinations each found one in five. None of the measured bumetanide or sildenafil patterns picked a repeat result in five.

**What changes now?** Use losmapimod as a lab comparison. These experiments tell us little about the amount of active drug reaching the brain or the effects on memory and everyday life.

## How we compared the same compounds

The primary gene score asks whether drug effects oppose the measured disease difference. At 1 µM, all six thresholds had to hold in at least two later runs. These include neuron rescue and preservation of neurons, astrocytes and microglia. The human neuron drug patterns were checked separately. The count data come from rat cultures.

We matched drug identities across the [RNA study](../lincs/README.md) and the [CellGemma comparison](../cell_state/README.md). Each method could pick five different compounds from the same 105. The chemical models had to predict each of the 95 chemical families without training on its results. We gave an equal vote to the gene score and to a ranking built from chemistry and Google CellGemma. Only the source of cell profiles changed between the two combinations. One used measured cells, the other [ParticleGAN 0.18.1](../current_v17/RELEASE.md) models fitted separately to the two groups.

These outcomes were already public and familiar from earlier work. The [new plan](https://github.com/difflabai/alz-perturb-gan/commit/dffc5d15b7cf7025b95e844f033dfd4ed2eb8a49) and [new rankings](https://github.com/difflabai/alz-perturb-gan/commit/d2fa82f6d3ff03ccdaadbab13ee32efbaf592775) were committed before scoring them together. The results show how each method would have done. A new test on other compounds is needed before changing how we select drugs.

See [the six count checks and exposure gaps](../glia/README.md) and [the two human neuron studies](../tissue_check/README.md).

[Neuron and glia study](https://doi.org/10.1016/j.isci.2024.109454) · [All rankings](rankings.csv.gz) · [First ten picks and measurements](slots.csv.gz) · [Results](results.csv) · [Uncertainty](intervals.csv) · [Reproduce](REPLAY.md)
