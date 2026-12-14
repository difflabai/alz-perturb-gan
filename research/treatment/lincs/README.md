# Does drug RNA help choose which neuron experiments to repeat?

**Use measurements from both neurons and supporting cells to decide what to repeat.** Six compounds qualified in the later runs among 105 with matching independent drug profiles. The chemistry and RNA rules missed all six in their first five picks. Taking the weakest measured margin from the first run found two. That rule requires measuring every drug first.

[Decision rule](PROTOCOL.md) · [Original neuron and glia test](../glia/README.md) · [Culture study](https://doi.org/10.1016/j.isci.2024.109454)

## Where the choices differed

The six thresholds cover neuron rescue under challenge, resting neuron counts and astrocyte and microglia counts both at rest and during challenge. Confirmation requires all six in at least two of the next three rat-culture runs at 1 µM. We excluded whole chemical families in fitting, leaving 95 groups in the comparison. These are repeat measurements from the original screen.

* The weakest first-run margin selected **medroxyprogesterone acetate** and **losmapimod** in the first two slots. They qualified in two and three later runs, respectively. Ranking by the first neuron rescue measure alone found zero in five. The [exposure check](../glia/README.md) and [human-cell comparison](../glia/p38/share.md) limit what follows. Neither outcome shows preserved cognition.
* Chemistry plus RNA chose miglustat, epinephrine, L-694458, enalapril and PND-1186. L-694458 qualified in one later run. The other four qualified in none. The same model ranked neflamapimod 45th, AZD1981 47th and losmapimod 91st. Adding the joint ParticleGAN projection moved losmapimod to 92nd.
* Removing the p38 compounds left one hit for the measured minimum and zero for the mixed model. On the 90 parents with images as well, chemistry and chemistry plus images each found one hit. These subsets use the same underlying experiments.

| Ranking | Confirmed in five | Unresolved slots | Average precision |
| --- | ---: | ---: | ---: |
| Training mean | 0 | 0 | 0.040 |
| Three chemical neighbors | 0 | 0 | 0.082 |
| Three RNA neighbors | 0 | 0 | 0.065 |
| Chemical structure | 0 | 0 | 0.130 |
| Measured RNA | 0 | 0 | 0.046 |
| Chemistry plus measured RNA | 0 | 0 | 0.051 |
| Cell-line count and agreement | 0 | 0 | 0.045 |
| Mixture plus measured contrast | 0 | 0 | 0.048 |
| Mixture plus joint ParticleGAN | 0 | 0 | 0.047 |
| Mixture plus separate ParticleGAN fits | 0 | 0 | 0.050 |
| First-run rescue measured on every compound | 0 | 0 | 0.168 |
| First-run minimum measured on every compound | 2 | 0 | 0.544 |

Paired 95% intervals for the average precision difference of chemistry plus RNA spanned −0.170 to +0.022 against three chemical neighbors, −0.292 to +0.007 against the chemical kernel and −0.015 to +0.033 against the coverage control. Against the measured minimum the interval was −0.810 to −0.114. With one quarter, one half and all training groups, mixed-model average precision was 0.085, 0.076 and 0.051.

Expression data covered 1 to 118 cell lines per parent, median 14. Twelve parents had an exact 1 µM measurement. Restricting to the 87 with a measurement within twofold left no hits for the mixed predictor. Just **four** measured landmark genes overlapped the neuronal directions. Including estimated genes raised this to 92, with no hits for either ParticleGAN extension. This result applies to those sparse projections on unrelated cells. It cannot rule out a response measured in human neurons.

## How to check the comparison

The [LINCS signatures](signatures.csv) are processed 24-hour expression profiles from other cell lines. The mixture weights structure and RNA equally. [Condition matches](selected_levels.csv.gz) · [Coverage](summary.csv) · [Gene overlaps](axes.csv)

[Five-slot lists](https://github.com/difflabai/alz-perturb-gan/blob/863a714/research/rounds/2026-12-12-lincs/picks.json) were frozen before comparing the new rankings. These are retrospective experiments on known outcomes. Intervals condition on the fitted rankings and resample chemical families 10,000 times. The counts use five slots per rule, including any unresolved slots. The [previous image comparison](../morphology/README.md) covers different subsets.

[Predictions](predictions.csv) · [Slot results](slots.csv) · [All variants](performance.csv) · [Intervals](intervals.csv) · [Errors](errors.csv) · [Learning curves](learning.csv) · [Family omissions](omitted.csv) · [Replay](https://github.com/difflabai/copd-perturb-gan/blob/0bcecf7/research/treatment/lincs/REPLAY.md)
