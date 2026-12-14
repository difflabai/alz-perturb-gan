# Did direct feedback select a more repeatable neuronal response?

**One game controller found L-838417 without the warning for BX-795.** The first observation already found L-838417, as did a simple choice among the starting preferences. It met the joint cell-count threshold in two of three later runs. None of the game choices passed in all three.

The [rat study](../../glia/README.md) measured neurons and supporting cells under inflammatory stress. Each hit had to meet all six thresholds in at least two later runs. A warning indicates a neuron-only result that did not achieve joint confirmation. Neither endpoint measures memory or independent living.

We used 69 entries from 62 families to train and 33 from 30 other families to select the rule. Of the 33, only **one** was a confirmed hit. Among 123 entries from 121 test families there were two hits, five warnings and one unresolved result. [Earlier network exposure](membership.csv) was possible for 60 of the 102 development entries and absent in the known neuronal training set for the final 123. Foundation-model overlap remains unknown.

## Results for five choices

The [linked forecasts](../extension/README.md) include CellGemma, the trained neuronal networks and ParticleGAN cell profiles under the ALZ Unified v17 formulation. A second use of ParticleGAN 0.18.0 searched over 16 preferences. The game configuration changes only this search. Populations use seeds 22 and 251. An unsuccessful fit contributes no list.

| Rule | Seed 22, hits / warnings | Seed 251, hits / warnings |
|---|---:|---:|
| First measurement | 1 / 1 | same rule |
| Fixed linked score | 0 / 0 | same rule |
| Ridge regression, 35 or 69 training entries | 0 / 0 | same rule |
| ParticleGAN with ALZ settings | [fit failed](primary-22.json) | 0 / 0 after [retry](primary-251.json) |
| ParticleGAN with game settings | 0 / 0 | 1 / 0 |
| Earlier game preferences from other studies on these inputs | 0 / 0 | 0 / 0 |
| Best of the 20 initial settings on selection families | 0 / 0 | 1 / 0 |
| Average of the 20 | 0 / 2 | 0 / 0 |

The two game searches offered 19 and 22 distinct sets of five on the selection panel, compared with just one in the completed primary search. Across their 24 proposals, the game runs averaged 0.125 and 0.25 test hits per list. The second winner dropped L-838417 when the initial reading was removed. It kept the hit without the two generated profile inputs. These are checks on the fixed rule after selection.

## Five more slots

In the exploratory ten-slot comparison, regression alone got zero hits and no warnings. Taking its first five and adding the two game lists in separate comparisons produced zero and one hit with no warnings. The latter tied the simpler choice among the 20 starting settings. The first measurement alone at ten got one hit with two warnings. None of these lists yielded a three-of-three hit. The starting populations do not supply biological replication.

No ranking met the criteria to justify a new test. A useful next observation for a drug would be preserved function in human neurons with supporting cells at a plausible unbound brain concentration. [Stimulation results in human cells](../../plasticity/README.md) · [Limits of drug and concentration recognition](../../glia/p38/model/README.md)

## Were the neural inputs needed?

L-838417 stayed in the second game list when all neural forecasts were removed together. Its initial reading mattered more. A post hoc refit of the smaller regression without any neural forecasts found the same compound in five with no warning. At ten, that regression with or without neural forecasts got one hit and one warning. The full regression got no hits or warnings in either case. The paired regression without neural forecasts found one hit with no warning in ten. No refit recovered a second hit. None reached the [criterion for further study](INPUTS.md).

[Fixed preferences and removed inputs](input_checks.csv) · [Individual choices](input_lists.csv) · [Refit design](INPUTS.md) · [Refitted weights](refits.csv) · [Lists](../../../rounds/2026-12-13-inputs/picks.json) committed in [426b3dd](https://github.com/difflabai/alz-perturb-gan/commit/426b3dd) · [Refit results](refit_results.csv)

## Audit trail

These are historical tests. We already knew the biological results. Within this comparison, the optimizer could use the later outcomes of development families only. We fixed the [five choices](../../../rounds/2026-12-13-within/picks.json) in [8bb4fac](https://github.com/difflabai/alz-perturb-gan/commit/8bb4fac) before joining those lists to the outcomes. The [ten choices](../../../rounds/2026-12-13-coverage/picks.json) in [ce71fdb](https://github.com/difflabai/alz-perturb-gan/commit/ce71fdb) followed the five-slot result. They test an idea raised by the bone data. They cannot independently validate it. We skipped duplicate compounds and filled open slots in regression order.

[Same-assay design](DESIGN.md) · [Family assignments](membership.csv) · [Training and selection labels](development.csv) · [Preferences](settings.csv) · [Search](search.csv) · [Proposals](proposals.csv.gz) · [Selection history](history.csv.gz)

[Five-slot results](yield.csv) · [Compound readings](picks.csv) · [Family sensitivity](pairs.csv) · [All proposal yields](distributions.csv) · [Decision](decision.json) · [Extra slots](COVERAGE.md) · [All budgets](coverage.csv) · [Replay](https://github.com/difflabai/copd-perturb-gan/blob/research/treatment-focus/research/treatment/feedback/within/REPLAY.md)

[All three assays](https://github.com/difflabai/copd-perturb-gan/blob/research/treatment-focus/research/treatment/feedback/within/README.md) · [Earlier cross-study results](../README.md)
