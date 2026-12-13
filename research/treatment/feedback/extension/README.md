# Did the learned preferences improve later neuronal results?

**The generator found no additional hits over the first observation.** Some lists avoided a neuron-only warning. The apparent benefit depended on chemical family and starting preferences. Favor direct checks of neurons, astrocytes and microglia together.

The other 102 chemical parents from the [historical rat assay](../../glia/README.md) included six hits, 15 warnings and one unresolved outcome. These families were distinct from the original eligible families. Some were used in training. The [new RNA fits](https://github.com/difflabai/copd-perturb-gan/blob/research/treatment-focus/research/treatment/feedback/extension/README.md) excluded all study families and retained 278 of 384 neuronal examples. We preserved CellGemma E4B, ParticleGAN 0.18.0 ALZ Unified v17 cell profiles, three neuronal networks and chemistry. These screens were already known. [Nominations before rescoring](https://github.com/difflabai/alz-perturb-gan/commit/cdf9bea)

## Fixed preferences

Each cell is hits / warnings among five. The right column restricts the search to 42 parents with no known relative in the training set of the neuronal networks. Four of those 42 passed and four gave warnings. One was unresolved.

| Transferred rule | All 102 | Outside neuronal training |
|---|---:|---:|
| First observation | 2 / 3 | 3 / 1 |
| Linked RNA score | 0 / 0 | 0 / 1 |
| ParticleGAN, ALZ settings | 2 / 2 | 3 / 1 |
| ParticleGAN, game settings, first run | 2 / 1 | 3 / 0 |
| ParticleGAN, game settings, second run | 0 / 1 | 0 / 1 |

The second ALZ fit failed. We kept each original winning set of preferences fixed when changing the inputs. In the 42, the initial measurement recovered **losmapimod, AZD1981 and neflamapimod**. The primary rule and first game controller recovered the first two plus saxagliptin. In the [earlier plate sensitivity](../../glia/README.md), tightening both glial thresholds to 90% retained losmapimod and neflamapimod only. A tie in counts can still change which mechanism would be investigated.

## Generated profile inputs

Across 1,024 paired matched Gaussian searches the full rule averaged 1.396 hits and 1.897 warnings per five in the 102. Adding the generated inputs changed hits by +0.013 and warnings by −0.068. Under fresh uniform sampling the changes were +0.008 and −0.055. Under the elite average they were −0.008 and −0.088. These repeated draws contain no extra animals. Zeroing one family’s warning credit at a time gave −0.143 to +0.027 for the Gaussian comparison. The warning reduction depended on selecting fulvestrant 98 fewer times. In the 42, changes were +0.011 hits and −0.058 warnings, with the latter ranging from −0.058 to −0.008 under the same sensitivity.

Of 102 parents, 71 had primary PRISM growth coverage, 25 had secondary coverage at 2.5 µM. Among those 71 the matched change was −0.091 assay warnings and −0.033 low-growth flags. Cancer lines cannot establish preservation of neurons or glial function. See [p38 at human exposures](../../glia/p38/model/README.md) and [AZD1981 across challenges](../../glia/azd1981/README.md) before interpreting a rat cell count as a reason to advance a compound.

[Scores](scores.csv) · [Effects](effects.csv) · [Contributions](selections.csv.gz) · [Choices](choices.csv.gz) · [Index](index.csv) · [Input hashes](lock.json) · [Replay](https://github.com/difflabai/copd-perturb-gan/blob/research/treatment-focus/research/treatment/feedback/REPLAY.md)
