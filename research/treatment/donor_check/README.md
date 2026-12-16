# Did the Alzheimer’s signals hold up in other nerve cells?

**Neither trazodone nor vorinostat showed a consistent change across the nerve cells we checked.** We found a six-hour comparison for 21 medicines. Vorinostat moved gene activity in the intended direction in all 12 control lines, but only two cleared the target. In a separate neuron study, none of eight paired cultures cleared it at the same concentration.

![Trazodone passed in zero of 12 early cell lines, vorinostat in two of 12. Vorinostat passed in zero of eight paired neuron cultures from two lines.](../../../docs/donors.svg)

Early cells were nerve cell precursors from control donors. Each neuron pair compares treated cells with untreated cells from the same line and batch. The experiments differed in duration. Neither measured memory.

[Check each level](levels.csv) · [Results by donor group](profiles.csv) · [Controls](controls.csv) · [Original decisions](../parent_levels/README.md) · [Reproduce](REPLAY.md)

## What changed?

**20 of the 21** lacked enough data in the original search. We matched names at 26 concentrations to the [six-hour study](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE119291). No drug cleared our 0.05228 cutoff in every control line. Each comparison had 10–12 lines. Five medicines had a measurement within the earlier lower blood estimate.

| Medicine | Level in µM | Control lines above target |
| --- | ---: | ---: |
| Bosutinib | 0.01 | 0 / 11 |
| Chlorpromazine | 0.03 | 1 / 11 |
| Quetiapine | 0.3 | 0 / 11 |
| Amoxapine | 0.1 | 0 / 12 |
| Risperidone | 0.03 | 0 / 11 |

Other [blood measurements](../source_check/README.md) put the last two below those levels. Of 25 [planned pairs](../missing_levels/README.md), only risperidone had one nearby measurement within a factor of two. It was a six-hour test, so we still lack the original 24-hour pair.

### Why check vorinostat again?

**Trazodone** at 1 µM cleared the target in 0 of 12 control lines. Six moved in the desired direction. A different control adjustment gave one pass. [Earlier neuron measurements](../repurpose/README.md#the-neuron-check) also missed the amyloid target.

**Vorinostat** at 1 µM moved in the desired direction in 12 of 12 control lines and 12 of 12 lines from people with schizophrenia. Just two lines per group cleared our direct target, and none cleared it with ParticleGAN’s pattern. The 24-hour reading at 1.11 µM was negative. These are distinct experiments. The lines spanned eight plates and shared a layout. Using the two nearest vehicle wells kept the direction but left zero control lines above target. Even 16 of 275 control wells without a drug cleared the cutoff when compared with other controls. We selected this lead after seeing the first results, then [fixed a follow-up](NEURONS.md) before scoring a different experiment.

### Did it hold in neurons?

**No.** We paired cultures from [GSE115205](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115205) with their controls after several days of exposure. These were two lines, one control and one carrying a tau variant. Some comparisons share a control. Neither study had a group of people with Alzheimer’s disease.

| Vorinostat | Pairs moving in the desired direction | Pairs clearing the cutoff |
| --- | ---: | ---: |
| 0.5 µM | 1 / 8 | 0 / 8 |
| **1 µM, matching level** | **1 / 8** | **0 / 8** |
| 2.5 µM | 2 / 10 | 0 / 10 |

At 1 µM both source lines had negative median scores. Averaging gene changes first gave −0.014 and −0.036. A rank-based check gave no positive pairs at this level. No pair at any level cleared the cutoff with the generated direction. [Every pair](neuron_pairs.csv) · [By line](neurons.csv)

All three levels exceed the second free blood estimate of 0.348 µM, and only 0.5 falls below the first estimate of 0.919 µM. A [small study in children with cancer](https://link.springer.com/article/10.1186/s40478-020-00953-2) measured 0.0064–0.1972 µM in cerebrospinal fluid. Fluid levels in that setting cannot establish free drug in an adult’s brain. A [different screen](https://pmc.ncbi.nlm.nih.gov/articles/PMC5894944/) reported a change in maximum neurite length at 0.5 µM ([table S3](https://www.biologists.com/movies/DMM_Movies/DMM031906/TableS3.xlsx), Z score 4.94). That measures cell shape. The [Alzheimer’s trial](https://clinicaltrials.gov/study/NCT03056495) stopped for insufficient recruitment after nine people and had no posted results in our snapshot. There is no evidence of memory preservation from these tests.

The separate myeloid panel had 20 medicines with all three donors. None cleared the direct cutoff in all three. Even the [pitavastatin signal in the bone search](https://github.com/difflabai/osteoporosis-perturb-gan/blob/main/research/treatment/donor_check/FRACTURES.md) cleared the Alzheimer’s cutoff in zero of three. Blood cells cannot establish a brain effect.

## Did ParticleGAN help choose medicines?

On 18 medicines, the first ParticleGAN ranking tracked the new scores slightly better than regression. A second fit did worse. No drug cleared the target in all control lines. No top ten contained a medicine that cleared the target in every donor within the earlier lower blood estimate. We found no reliable advantage here.

We used the [existing ParticleGAN 0.18.1 and CellGemma rankings](../repurpose/PROTOCOL.md). One use of ParticleGAN makes a second gene pattern from the original data. Another proposes combinations of model scores. The table tests rankings against what the outside lab actually measured. No generated sample counts as a donor.

All methods ranked the same 18 medicines at the lowest positive level offered, selected before checking the result. Three of the 21 lacked complete predictions. The table uses the lowest level, one per medicine. A hit here means clearing the gene threshold in all eligible donors at the tested level, even if it is too high. The overlap column counts picks shared with regression. Higher rank agreement is better. A difference interval spanning zero leaves the order uncertain.

| Method | Hits in first 10 | Overlap | Rank agreement | 95% range for difference vs regression |
| --- | ---: | ---: | ---: | ---: |
| ParticleGAN | 0 | 7 | 0.53 | -0.33 to +0.44 |
| ParticleGAN repeat | 0 | 8 | 0.37 | -0.42 to +0.18 |
| Regression | 0 | 10 | 0.48 | +0.00 to +0.00 |
| Regression without ParticleGAN | 0 | 10 | 0.50 | +0.00 to +0.11 |
| Other cells | 0 | 8 | 0.50 | -0.27 to +0.32 |
| CellGemma drug | 0 | 5 | -0.15 | -1.13 to -0.05 |
| CellGemma measured | 0 | 6 | 0.07 | -1.04 to +0.21 |
| CellGemma generated | 0 | 7 | 0.04 | -1.04 to +0.18 |
| Fingerprint | 0 | 5 | -0.10 | -1.08 to -0.01 |

Spearman correlation uses the median direct score. Each of 2,000 paired resamples drew whole chemical families with replacement. These small panels test agreement in a different setting. They do not estimate the chance of clinical success. [Results and intervals](models.csv) · [Members and omissions](comparison_set.csv) · [All rankings](order.csv.gz)

## What counted?

We [fixed the rules](PLAN.md) and [sealed the rankings](PREDICTIONS.sha256) before scoring the new profiles. These are secondary analyses of existing public data. We kept the old cutoff and compared only measured genes shared by the experiments. The score is the negative correlation of the drug change with the earlier gene pattern. Cell loss, stress, cell composition and assay differences can all change it. The original two concentrations, cell type, 24-hour duration, growth check and exposure requirements still apply to the [main search](../../../README.md).

* [GSE119291](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE119291) used name links, including a check after removing a final salt label. We could not verify the chemical structure from those names. We omitted nominal zeros. Each treated well is compared with its own batch’s vehicle. A549 is one line. The neural analysis required at least eight control lines. Repeated phases count once per line. [Plate checks](positions.csv) were exploratory.
* [OP3](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE279945) used full recorded parent structures. We summed raw counts by well within each donor. The comparison used the same library’s vehicle and at least 20 cells in each well. We also checked other cell labels, T cells, 50 cells per well and pooled controls. Each donor counts once. [All test compounds](layout.csv) are an exploratory comparison after seeing the planned results.
* [Original lab comparisons](levels.csv) use a measured concentration within a factor of two. The comparison with [planned levels](proposed.csv) allows 1.25-fold and twofold windows and requires distinct readings. No complete pair emerged. We never combined a reading from a different hour, tissue or donor group with the original test.

[Design details](DETAILS.md) · [Coverage](coverage.csv) · [Recorded drugs and exclusions](screened.csv.gz) · [Controls by batch](paired_controls.csv.gz) · [Methods and replay](REPLAY.md)
