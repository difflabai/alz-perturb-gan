# Alzheimer’s treatment study notes

[What to test next](README.md) · [Project overview](../../README.md) · [Data and methods](EVIDENCE.md)

**Ask whether people retained more everyday function.** In [21 placebo comparisons](trial_effects/README.md), five favored treatment on one specified endpoint. Galantamine and donanemab showed slower decline on both cognitive and activity measures in different populations. [The linked networks](transfer/README.md) and fingerprints both picked rilapladib. A [follow-up in brain tissue](vascular/README.md) gave little support for a local enzyme mechanism. An effect in the circulation remains possible. The trial did not establish an everyday benefit.

[Trial results and serious event counts](trial_effects/TRIALS.md) · [Populations and exposures](trial_effects/populations.csv) · [Model comparison](transfer/comparison.csv)

[Three additional human comparisons](human_use/README.md) found a cognitive result on sodium oligomannate with uncertain everyday benefit. Neither cilostazol nor the primary huperzine A comparison showed a clear benefit.

[Earlier memory loss tracked three microglial genes](vascular/share.md) in Seattle. Accounting for neuropathology weakened that result. In [13 immunized donors](vascular/immunization/README.md), the same genes in mixed tissue did not clearly track remaining plaques. There is no basis here for suppressing the signal.

## Which cell results merit follow-up?

The [linked models](mechanisms/README.md) and a [search over 16 preferences](feedback/README.md) matched the first measurement on further neuron and glia hits. The pattern persisted in [102 additional compounds](feedback/extension/README.md). In a separate test, [CellGemma recognized drug and dose](glia/p38/model/README.md) more readily than it recovered the order of measured responses. [Human stimulation data](plasticity/README.md) favored the chemical model alone over the linked ranking.

[Learning from the same screen](feedback/within/README.md) let one controller retain the single hit without the warning. Removing all neural forecasts preserved the hit. It passed in two of three later runs.

The earlier [AZD1981](glia/azd1981/README.md) and [p38](glia/p38/README.md) results justify questions about challenge conditions, support cells and attainable exposure. We have no demonstration from these experiments of preserved memory or daily function.

## Earlier follow-up priorities

**Prioritize independent replication of the EC5026 learning result.** In clinical research, assess cognition and daily function together. None of these models has shown a new way to preserve memory or independence in people.

[EC5026 figure and replication request](ephx2/share.md) · [Clinical analysis](rivastigmine/README.md) · [Questions about outcome labels](rivastigmine/clarification.md)

[Checking source phenotypes](human_targets/README.md) traced the strongest EPHX2 genetic match to a polygenic risk score. It adds no independent clinical support for EC5026.

## Which compound is worth following?

In [20 mice](ephx2/MOUSE.md), time to escape fell **4.24 seconds per day faster** with EC5026 than with vehicle. This was exploratory and partly depended on the last training day. None of the four planned behavioral tests survived adjustment. Ask an independent group to assess the learning rate alongside delayed retention, swim speed, missing observations and brain target engagement. Human central exposure remains unresolved.

Two other compounds merit narrower questions. [Losmapimod](glia/p38/share.md) and [AZD1981](glia/azd1981/share.md) met the neuron and supporting-cell count thresholds in all three rat culture repeats. Human cell results depended on normalization or the presence of a challenge. Require neuronal function at credible unbound brain exposure. A [clinical drug interaction](glia/azd1981/README.md) adds a concern for AZD1981.

## What could change care?

[Simulating extra follow-up](monitoring/README.md), the ParticleGAN list included 11 of 35 people whose cognition and daily function both declined. The two-score baseline reached 19 with the same 66 slots. The model favored people with better daily function. Assess need separately from change. [Figure and discussion draft](monitoring/share.md)

During [open-label patch treatment](rivastigmine/README.md), 82 of 198 people maintained cognition and everyday function, 81 maintained only one measure and 35 maintained neither. These are the same people analyzed in [PR 90](https://github.com/difflabai/alz-perturb-gan/pull/90). The file omits 102 enrollees and lacks an untreated group. A model with 18 features missed 30 of the 116 participants whose scores worsened. Check the table labels before pooling trials. Keep monitoring both outcomes.

## What did ML add?

* In the [genistein check](https://github.com/difflabai/osteoporosis-perturb-gan/blob/c49c502/research/treatment/genistein/model/README.md), the longer prediction matched one of four measured concentrations. The neuron scores failed the control and exposure checks.

* [Longer CellGemma outputs](ephx2/EXTENDED.md) ordered 10 of 16 inhibitor-versus-weak pairs correctly on a measured neuronal RNA comparison, tying chemistry.
* [Separate ParticleGAN fits](current_v17/FULL_RNA.md) had 13.2% higher expression error than the strongest baseline. [Measuring supporting cells](glia/README.md) changed which compounds looked promising.
* Across [225 compounds](cell_state/README.md), the weakest of six measurements on the first run identified two repeatable successes in five. The primary ParticleGAN and CellGemma ranking found none. [RNA comparison](lincs/README.md) · [Held donor ranks](cell_state/GENES.md)

[Full evidence and replay](EVIDENCE.md) · [Shared sources](EVIDENCE.md#where-the-evidence-overlaps) · [Earlier reports by commit](previous.csv) · [Scoring rules](../PROTOCOL.md)
