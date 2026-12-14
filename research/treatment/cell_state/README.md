# The first culture run found two repeatable results. The primary model found none.

**Measure neurons and supporting cells together before choosing repeats.** Of 225 compounds in 204 families, eight met all six count thresholds in at least two later runs. Two others lacked enough observations to rule out confirmation. The primary [frozen five](https://github.com/difflabai/alz-perturb-gan/commit/dbb792a) each missed in all three later runs. The assay comes from [Birkle et al.](https://doi.org/10.1016/j.isci.2024.109454). It measures rat-cell counts. These data cannot establish effects on human memory or independence.

[Three-screen figure](https://github.com/difflabai/copd-perturb-gan/blob/1fcd6fc/research/treatment/cell_state/share.md) · [Comparison code and replay](https://github.com/difflabai/copd-perturb-gan/blob/1fcd6fc/research/treatment/cell_state/REPLAY.md) · [Profile ranks](GENES.md) · [Protocol](PROTOCOL.md)

## Why a forced list can mislead

The primary ranking combined chemical structure with the change in Google CellGemma’s drug representation between control and Alzheimer’s profiles from separate ParticleGAN 0.18.0 fits. We trained on the six first-run outcomes of **other** families. We ranked by the smallest predicted margin relative to the six thresholds. A negative margin means at least one threshold is predicted to fail. **Even the first choice fell below zero.** We retained all five choices to score the registered comparison.

| Primary pick · 1 µM in the assay | Predicted minimum margin | Measured first margin | Later confirmations |
|---|---:|---:|---:|
| SAR405 | −0.089 | −0.339 | 0/3 |
| Rotenone | −0.120 | −0.842 | 0/3 |
| Fipronil | −0.121 | −0.277 | 0/3 |
| PF-04991532 | −0.126 | −0.338 | 0/3 |
| Digitoxigenin | −0.126 | −0.321 | 0/3 |

For rotenone, the model predicted a resting neuron count of 99.0% of reference. The measured count was just **5.8%**. That discrepancy alone makes a strong case for retaining the untreated-condition check. No compound should be advanced because it appears on this list.

## What was more informative?

* Measuring the first [six outcomes](../glia/README.md) for **every** compound and ranking by the observed weakest margin captured medroxyprogesterone acetate (2/3) and losmapimod (3/3). Ranking only by first-run neuron rescue captured zero. The former requires more experiments than a prediction. The exposure review in that report also limits translation.
* The joint ParticleGAN version with chemistry found losmapimod at rank four. Removing it and neflamapimod left that version with zero. A representation taken before CellGemma received any cell profile selected medroxyprogesterone acetate on its own. A single success therefore need not imply that the cell state helped.
* The primary ranked losmapimod 15th, saxagliptin 98th, AZD1981 127th and neflamapimod 130th. Refitting on the 105 with [matched drug RNA](matched.csv) moved losmapimod into its five. The matched joint method added alfuzosin. Direct measurement of the weakest first margin still captured two. The [p38](../glia/p38/README.md) and [AZD1981](../glia/azd1981/README.md) comparisons address separate functional and exposure questions.

Primary average precision was 0.054, against 0.426 for the directly measured weakest margin. The paired 95% interval for the difference was −0.648 to −0.073 over families, conditional on these rankings. The interval against chemical structure was −0.084 to +0.005. Mean absolute error for the first-run margin was 0.131, 0.130 and 0.129 with a quarter, half and all training families. Three chemical neighbors scored 0.115 on full data. Across all 225 we counted missing confirmations as failures for average precision and flagged uncertain slots separately. As a [post hoc reference](chance.csv), a uniform random five would miss all hits 80–83% of the time depending on the two unresolved cases.

[All predictions](predictions.csv) · [Observations](observed.csv) · [Five choices per rule](slots.csv) · [Performance and sensitivities](performance.csv) · [Family intervals](intervals.csv) · [Training size](learning.csv) · [RNA overlap](matched.csv) · [Decision](decision.csv)
