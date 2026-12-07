# Did better balance carry over to daily function in nursing-home residents with dementia?

Of 24 people in the exercise arm who gained at least five points on the Berg Balance Scale at 12 weeks, **9 maintained or improved their Barthel Index, 10 lost daily function and 5 lacked a paired daily-function score**. Among 15 balance gainers in the leisure arm, the corresponding counts were 8, 4 and 3. A care team interested in preserving independence can measure a person's daily activities directly as well as tracking balance. These post-treatment groups describe what happened to the same people and do not estimate who benefits from being assigned exercise. [EXDEM trial](https://doi.org/10.1371/journal.pone.0126102) · [Participant data from Telenius et al.](https://doi.org/10.6084/m9.figshare.1314600.v1)

EXDEM enrolled residents with mild or moderate dementia who could rise from a chair with up to one person's help and walk six metres with or without a walking aid. Within 18 Norwegian nursing homes, 87 were assigned twice-weekly supervised functional strength and balance exercise and 83 to leisure activities for 12 weeks. Average attendance was 75% and 69% respectively. Investigators reported no exercise-related adverse effects. The file does not identify dementia subtype or facility. [Trial eligibility, allocation and attendance](https://doi.org/10.1371/journal.pone.0126102)

| Documented week-12 outcome | Exercise (87) | Leisure (83) | Exercise minus leisure per 100 (95% interval) |
| --- | ---: | ---: | ---: |
| Daily function maintained or improved | 41 | 34 | +6.2 (−8.6 to +20.5) |
| Daily function strictly improved | 30 | 21 | +9.2 (−4.6 to +22.4) |
| Daily function maintained and Berg gain ≥1 | 24 | 20 | +3.5 (−9.7 to +16.3) |
| Daily function maintained and Berg gain ≥5 | 9 | 8 | +0.7 (−8.8 to +10.1) |
| Daily function maintained and Berg gain ≥8 | 7 | 5 | +2.0 (−6.4 to +10.4) |

The table retains everyone randomized. The five-point balance gain was an analyst-selected threshold. Barthel ranges from 0 to 20 and Berg from 0 to 56. A stable total can include offsetting changes in individual tasks. Death precluded maintenance for one exercise participant and two leisure participants. Daily-function status was unknown in 17 and 14 respectively. Allowing those outcomes to take either value gives a sample exercise-minus-leisure difference from −10.7 to +25.7 points for maintaining daily function. The table's intervals describe sampling uncertainty for documented outcomes. [Definition and missing-data rules](PROTOCOL.md) · [All counts and bounds](results.json)

The authors reported carrying observations forward for dropouts. Ten week-12 Berg totals in the archive exactly equal baseline although all follow-up items are missing. We required all 14 Berg items to support each total, and all ten Barthel items at follow-up. Post-treatment measurements of seven withdrawn residents were excluded. Among people with usable paired measurements, mean changes were +3.39 versus +0.64 Berg points (74 versus 70 people) and +0.13 versus −0.70 Barthel points (69 versus 67). These available-case changes use different denominators from the publication. [Published methods](https://doi.org/10.1371/journal.pone.0126102) · [Measurement audit](clinical.json)

## Should the baseline Barthel score determine who receives exercise?

Each rule was developed without access to the 85 reserved residents’ outcomes. A baseline Barthel score was recorded for 80 of 85 in development and 83 of 85 in validation. Exercise was selected only if predicted to yield five additional documented preservations per 100 offers, an illustrative allowance for extra program burden. In validation, 12/22 exercise versus 12/24 leisure residents with baseline scores below 15 maintained daily function. Among residents with scores of 15 or higher the counts were 7/17 versus 9/20.

| Forecast | Reserved Brier error | Exercise offers / 83 | Estimated net successes per 100 |
| --- | ---: | ---: | ---: |
| Development arm frequency | 0.2552 | 83 | 43.6 |
| Development arm and baseline frequency | 0.2551 | 46 | 47.5 |
| ParticleGAN, primary | 0.2481 | 46 | 47.5 |
| ParticleGAN, challenger | 0.2495 | 46 | 47.5 |
| Leisure for everyone | — | 0 | 47.8 |

The primary model gave more accurate probabilities than the two empirical forecasts in this split. It selected exactly the same 46 people as the arm-and-baseline frequency rule. Its estimated net advantage was +3.9 equivalent successes per 100 versus exercise for everyone (conservative conditional 95% interval −21.8 to +28.7) and −0.3 versus leisure for everyone (−29.4 to +27.9). The results give no reliable basis to select or exclude a resident using this cutoff. Validation shares the original trial population. Facility-level uncertainty and effects in new homes require further data. [Held-out scores and policy comparisons](results.json)

## What independent trials measured

In UMDEX, 186 residential-care participants with dementia were randomized by cluster to functional exercise or a seated activity. Exercise improved the four-month Berg score by 4.2 points versus control (95% CI 1.8–6.6). The Barthel differences were 0.6 points at four months (−0.2 to 1.4) and 0.6 at seven months (−0.3 to 1.4). The investigators reported favorable subtype findings in non-Alzheimer dementia. EXDEM cannot test that interaction. Its own six-month report on the same people found a between-group balance advantage after twelve weeks without training. [Independent UMDEX trial](https://pubmed.ncbi.nlm.nih.gov/26782852/) · [EXDEM six-month follow-up](https://pubmed.ncbi.nlm.nih.gov/26630910/)

A separate year-long trial enrolled 134 ambulatory nursing-home residents with Alzheimer’s disease. Twice-weekly walking, strength, balance and flexibility sessions yielded 0.39 points less decline on the Katz daily-activity scale than routine medical care (P = 0.02). This supports a functional benefit for that longer program and comparator. The studies differ in duration, activities, comparator and outcome scale, so they cannot identify the contribution of extending an otherwise identical course. [Rolland et al., randomized Alzheimer’s trial](https://pubmed.ncbi.nlm.nih.gov/17302650/)

## Reproduction

Run these commands from this directory using the [pinned ParticleGAN environment](../replication_priorities/risk_readout/requirements.txt). Source verification downloads the public SPSS file or accepts a local copy with `--sav`. No participant identifiers are stored here. The four fits verify the released wheel and shared ALZ formulation, then read only development counts. The last command reproduces the results offline.

```sh
python -m pip install -r ../replication_priorities/risk_readout/requirements.txt pyreadstat pandas scipy
python -B source.py
for setting in primary challenger; do
  for seed in 22 251; do
    python -B fit.py "$setting" "$seed" || exit 1
  done
done
python -B evaluate.py
```
