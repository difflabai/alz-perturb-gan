# Can one donor identify the antibody or concentration worth retesting?

**Keep both concentrations.** The model correctly ranked the three antibodies at 3 and 5 µg/mL in recordings using material from a second brain donor. Carrying forward the first donor’s measurements gave the same rankings. Both placed 1C22 first and retained all six treatment measurements. At the lower concentration, 1C22 preserved 38% of the electrical response lost on challenge in the second donor, rising to 65% at the higher concentration, using the published bars. This supports including 1C22 as a laboratory comparator. Clinical benefit and tolerable human exposure for this antibody remain open. [Rankings](antibody_ranks.csv) · [Concentration decisions](dose_decisions.csv)

![Forecast and measured potentiation for each active antibody at both concentrations, and the gain from the higher concentration](antibody_plasticity.png)

## How much electrical function transferred?

The endpoint is long-term potentiation (LTP) in mouse hippocampal slices, measured as the average field response in the last ten minutes. All restoration estimates use that antibody experiment’s own vehicle and challenged controls. For example, for 1C22 the Br.4 controls were 212.5 and 153.4 normalized response points. The treated values were 175.7 and 192.1. A 100% restoration would equal the vehicle response. The rule permits skipping 5 µg/mL only when 3 µg/mL restores at least 50% and the higher concentration adds less than 15% of the original loss. These are thresholds for a laboratory measurement budget. [Held-out measurements](observed_doses.csv) · [Arm-level forecasts and scores](arm_scores.csv)

| Research antibody | Br.1 model, restoration at 3 / 5 µg/mL | Br.4 bars, restoration at 3 / 5 µg/mL | Br.4 displayed markers, restoration at 3 / 5 µg/mL |
| --- | ---: | ---: | ---: |
| 1C22 | 51% / 75% | 38% / 65% | 43% / 74% |
| SAR228810 | 35% / 51% | 31% / 43% | 31% / 42% |
| Aducanumab analogue | 17% / 57% | 23% / 57% | 24% / 57% |

The higher concentration added 28, 12 and 33 percentage points of the control gap, respectively, using the second donor’s bars. Neither seed proposed dropping any measurement at the primary thresholds or across the nine prespecified threshold combinations at 3,000 updates. The non-amyloid control bevacizumab restored 8% at 3 and −7% at 5 µg/mL in Br.4. Br.1 lacked the lower concentration for bevacizumab, so it cannot inform a two-concentration forecast for that antibody. [Source forecasts](dose_forecasts.csv) · [Measured comparisons](observed_doses.csv)

| Br.1 forecast, six equally weighted active arms | Mean error vs Br.4 displayed means | Mean error vs Br.4 bars | Distribution score (CRPS) |
| --- | ---: | ---: | ---: |
| Source observations carried forward | **4.69** | **4.74** | 18.31 |
| ParticleGAN primary, both seeds | 4.84 | 4.87 | **18.19** |
| ParticleGAN challenger, both seeds | 5.44 | 5.47 | 18.25 |
| Source bars carried forward | 7.59 | 7.60 | — |

Errors are mean absolute errors in normalized response points. Smaller values are better in all three columns. At 750, 1,500 and 3,000 updates the primary ensemble’s distribution score was 18.37, 18.21 and 18.19. Its final individual seeds had mean errors of 5.08 and 4.59 against displayed means. The small distribution-score gain did not improve mean accuracy or reduce the work of the screen. [Learning curves and both seeds](model_scores.csv)

Figure 6D shows four markers for Br.1 with low-concentration 1C22 where the caption reports eleven. Using drawn bars gives 23% restoration at that concentration, versus 51% from the displayed means. In the Br.4 vehicle group for 1C22, twenty markers are drawn and the caption gives fifteen. Both readings lead to the same primary measurement decision. Uncertainty in dose increments remains substantial. For 1C22, the Br.4 within-condition bootstrap interval for the gain spans −7 to +81 percentage points of the control gap. It varies the displayed slice recordings within one panel and cannot measure variation between people. [Counts by group](Br1_bars.csv) · [Br.4 counts](Br4_bars.csv) · [Conditional bootstrap intervals](uncertainty.csv)

## What did the model see?

The development set contains the displayed recordings from experiments with brain donor Br.1. Each of 15 antibody-by-condition groups had a separate network. All used the same training-only scale. Both ALZ Unified v17 settings and seeds 22 and 251 ran for 3,000 updates, with 4,096 draws per seed at three checkpoints. Each fit checked the installed ParticleGAN 0.16.2 source against the PyPI wheel current on 8 December 2026 and the canonical ALZ formulation hash. The empirical forecast simply carries the source recordings forward. Each of the six active target arms contributes equally to the model comparison. [Fit](fit.py) · [Frozen forecasts](forecasts.csv) · [Model states and draws](weights) · [Canonical formulation](../replication_priorities/inputs/formulation.json)

Br.4 supplied the second donor, in the same laboratory. One observation is a mouse hippocampal slice recording. The authors used a different animal for each slice within a treatment. Cross-arm animal links are unavailable. The source material represents two people across the two electrical panels. The separate human-neuron assay used material from three people, including Br.1, and summarized nine time points from three wells for each treatment. Model draws, wells, repeated times and animals do not add human donors. The results measure protection during challenge. There was no treatment initiated after a documented functional deficit. [Original experimental study, Figs. 4 and 6](https://doi.org/10.1186/s40478-023-01511-2)

The design is retrospective. The study text, caption and thumbnail were public and seen at design. Extraction diagnostics exposed target plot geometry before fitting. The [protocol and pre-fit amendment](PROTOCOL.md) document this. The source-only numeric forecasts were committed before extracting and scoring the full Br.4 records. Digitization preserves every identifiable plotted marker including overplotted symbols. It also stores drawn bar heights separately because several counts and means disagree. The panel D caption even gives different vehicle counts across comparisons within the same antibody block. Participant- or slice-level source files and cross-condition identities were unavailable. [Source markers](Br1_markers.csv) · [Target markers](Br4_markers.csv) · [Source count and mean audit](Br1_bars.csv) · [Target audit](Br4_bars.csv)

## Which antibodies belong in a functional comparison?

At 3 µg/mL, 1C22 preserved 77–81% of the neurite length lost with material from each of three donors. SAR228810 preserved 73–77%. The BAN2401 analogue came last of six in all three donors, with 39–44% protection. The study did not include BAN2401 in either electrical panel. Bapineuzumab gave 58–69% neurite protection, yet its antibody-alone control lowered mean potentiation by about 50 normalized points at the same concentration (143 versus 192, reported p = 0.005). The authors omitted it from the challenge comparison. Retain antibody-alone controls and include a clinically anchored benchmark in a new functional panel. [Neurite measurements](neurites.csv) · [Antibody-alone measurements](antibody_alone.csv) · [Original supplementary Fig. 9](https://pmc-oa-opendata.s3.amazonaws.com/PMC10007750.1/40478_2023_1511_MOESM9_ESM.pdf)

The clinical benchmark is lecanemab. Among 1,795 people with early Alzheimer’s disease, average 18-month worsening on CDR-SB was 1.21 points with lecanemab and 1.66 with placebo. The daily-activities scale favored treatment by 2.0 points. MRI-detected edema or effusion occurred in 12.6% versus 1.7%. The cell experiment used a research analogue. In a separate early trial the clinical antibody reached mean CSF concentrations of 0.263 and 0.116 µg/mL at 24 hours and 10–14 days after the last biweekly 10 mg/kg dose. The 3 µg/mL neurite test used about 11 and 26 times those values. A static laboratory concentration and bulk human CSF measure different exposures. These numbers cannot establish a tolerated brain exposure for 1C22 or SAR228810. [Clarity AD trial](https://doi.org/10.1056/NEJMoa2212948) · [Measured BAN2401 exposure, Table 5](https://doi.org/10.1186/s13195-016-0181-2)

1C22 is a laboratory comparator with no human cognition or daily-function result here. The SAR228810 phase 1 study registered 48 people and has no posted results on the registry. Aducanumab’s two pivotal trials gave high-dose CDR-SB differences of −0.39 and +0.03 points versus placebo. A high laboratory rank cannot resolve that clinical disagreement. A new comparison could change the research priority if an antibody reproducibly preserves electrical function in additional donors at a concentration supported by human exposure, while preserving function in its antibody-alone control. [SAR228810 trial](https://clinicaltrials.gov/study/NCT01485302) · [Aducanumab trials](https://doi.org/10.14283/jpad.2022.30)

## Replay

All 31 drawn electrical bar heights were independently recovered from a separate pixel rendering with pdftoppm, within 1.70 normalized points of the vector measurements. An independent calculation integrated the forecast and outcome distribution functions to verify the primary and empirical scores. All 30 matched pairs of primary and challenger archives differed in at least one saved array. Two fresh fits reproduced every saved array for their respective runs. [Independent checks](verify.py)

Run from this directory with the [ALZ ParticleGAN environment](../replication_priorities/risk_readout/requirements.txt), pandas, SciPy, Pillow, Matplotlib and Poppler. The two PDF readers download and verify the originals when their paths are absent. The commands compare against the committed outputs. To rebuild the model archives, use `fit.py ANTIBODY ARM SETTING SEED --write` for the 15 source groups, two settings and two seeds. Omitting `--write` compares the fresh fit with every saved array.

```sh
python -B source.py /tmp/wang-antibodies.pdf Br1
python -B structure.py /tmp/wang-antibodies.pdf
python -B alone.py /tmp/wang-antibodies-alone.pdf
python -B forecast.py
python -B source.py /tmp/wang-antibodies.pdf Br4
python -B score.py
python -B verify.py /tmp/wang-antibodies.pdf
python -B figure.py
```
