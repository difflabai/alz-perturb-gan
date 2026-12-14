# What did the other two studies teach us about neurons and glia?

**The first run recovered the same measured hit as the main ParticleGAN rule.** In this [rat screen](../glia/README.md), a parent needed to retain neurons and both supporting cell types under six thresholds in at least two of three later runs. Of 123 eligible parents, two passed, five gave neuron-only warnings and one remained unresolved. This is an inflammatory challenge. It cannot establish a treatment effect on memory or independence.

[Learning from the same screen](within/README.md) let one controller retain the single hit without the warning. Removing all neural forecasts preserved the hit. It passed in two of three later runs.

The [shared report and figure](https://github.com/difflabai/copd-perturb-gan/blob/research/treatment-focus/research/treatment/feedback/README.md) cover the 16 preference inputs, training on the two other assays, both ParticleGAN 0.18.0 configurations and family restrictions. The endpoints were known from previous work. No later rat response entered the reward for this ranking.

| Rule | Population 22, hits / warnings | Population 251, hits / warnings |
|---|---:|---:|
| Initial observation | 1 / 1 | same rule |
| ParticleGAN, ALZ settings | 1 / 1 | training failed |
| ParticleGAN, game settings | 0 / 0 | 0 / 0 |
| Elite average | 1 / 1 | 1 / 1 |
| Fresh uniform | 0 / 1 | 0 / 0 |
| Matched Gaussian | 0 / 1 | 0 / 0 |

The two positive first-population lists from the initial observation and the main generator both found **L-838417** in two later runs and flagged **BX-795**, which cleared all criteria only once. No three-of-three hit survived on those lists. The first full refit removing the generated-state inputs gave the same counts. Starting from the two alternate controller lists, both five-slot lists remained without a hit under [independent numerical replay](standalone/yield.csv), despite only one and two shared choices. [Math library checks](https://github.com/difflabai/copd-perturb-gan/blob/research/treatment-focus/research/treatment/feedback/NUMERICS.md)

Over 1,024 matched Gaussian controls the average dropped from 0.470 to 0.404 hits when including generated profiles. Warnings rose from 0.249 to 0.298. Removing **all** CellGemma inputs gave 0.654 warnings. Much of that apparent benefit came from choosing BX-795 less often (205 versus 635 lists). The warning advantage disappears on removing its family’s contribution. [Additional compounds](extension/README.md)

[Fixed lists](https://github.com/difflabai/alz-perturb-gan/commit/4715912) · [Independent lists](https://github.com/difflabai/alz-perturb-gan/commit/f52f2a9) · [Measurements](measured.csv) · [Choices](picks.csv) · [All rules](yield.csv) · [Repeats](stability/repeats.csv) · [Paired differences](stability/paired.csv) · [Loss of one family](stability/drop_credit.csv)
