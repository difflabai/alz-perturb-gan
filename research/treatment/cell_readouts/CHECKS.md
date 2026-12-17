# What happened to the apparent leads?

Across the three projects we could check more than one kind of reading on the same drug sample in **332 drug–disease comparisons**. They cover **237 distinct medicines** and 406 distinct sample IDs. Of the 332, **217** had too little data for the original decision. Those 217 represent 171 medicines. We did not change any of those original decisions.

## COPD

We linked 288 observations for 52 medicines. We could compare both [bronchial markers](https://pmc.ncbi.nlm.nih.gov/articles/PMC10331698/) and total protein at one concentration. The readings are percentages of the control. Ten drugs had 16 observations with both markers at or below 70%. Nine drugs had at least two measurements for each component of one such observation. **None** kept protein at or above 80%. Four observations, across clotrimazole, raloxifene and tamoxifen, would pass a weaker check dividing each marker by the remaining protein and ignoring the protein minimum. Low total protein can itself distort a ratio. Only four medicines had additional IL-8 data at matching levels. None of those additional readings coincided with a two-marker hit.

Raloxifene at 40 µM came closest. IL-1α was at 14.5%, MMP-1 at 43.2% and protein at 70.8%, with just one observation per component. We do not know that the same well supplied every readout. The archive provides normalized measurements. We could not re-establish each plate’s control. Changes in these markers do not demonstrate a healthier airway.

## Osteoporosis

We could match 3,945 observations for 168 medicines. Of these, five observations met the +30 point rule for the [vitamin D receptor reporter](https://pubchem.ncbi.nlm.nih.gov/bioassay/743241). Dronedarone accounted for one and tamoxifen for four. The ATP signal was down 96 to 105 points each time. The scale can go past 100. This measures response relative to controls and cannot tell us the percentage of living cells. The [source describes a kidney cell line](https://opendata.ncats.nih.gov/public/tox21/assay/slp/tox21-vdr-bla-agonist-p1.pdf). We found **no readable receptor hit with a preserved energy signal**.

Three of the five had corroboration on the reporter channel measuring a gain. The other reporter channel failed the control check. No signal cleared the initial energy requirement for the antagonist comparison. Neither additional liver-cell test gave a defensible twofold comparison. Some ATP measurements lack original well records. Requiring raw records on both sides leaves zero pairs to assess.

## Alzheimer’s

We could match 2,436 observations from the [two enzyme tests](https://pmc.ncbi.nlm.nih.gov/articles/PMC8041433/). None had identical concentration grids. We used the nearest different levels within a factor of 1.25. Risperidone and pramipexole each met both original targets at one level. **Trimethobenzamide** met both twice. Its record concerns a salt with a quality pass for a related sample only. Requiring an exact structure or a direct quality pass removes this result.

We required at least a 30-point fall in the activity of acetylcholinesterase in both initial tests. We then checked further measurements [with](https://pubchem.ncbi.nlm.nih.gov/bioassay/1347399) and [without](https://pmc.ncbi.nlm.nih.gov/articles/PMC9884470/) liver components. The two additional tests use the color test concentration. We looked at all four results at the levels of interest. The original rule for a signal and the secondary checks are separate.

| Drug | Color µM | Fluorescence µM | Color | Fluorescence | With liver components | Without |
|---|---:|---:|---:|---:|---:|---:|
| Trimethobenzamide | 11.49 | 12.85 | −59.2 | −38.1 | +0.2 | −25.0 |
| Trimethobenzamide | 25.70 | 28.74 | −75.8 | −57.6 | 0.0 | −57.8 |
| Pramipexole | 54.57 | 61.01 | −42.0 | −62.7 | +0.4 | −3.5 |
| Risperidone | 25.70 | 28.74 | −31.7 | −34.7 | −0.1 | −14.1 |

The largest mean peak we used for trimethobenzamide was [5,211 ng/mL in plasma](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2001/017531_S010_TIGAN_CAPSULE_AP.pdf#page=28), about 13.4 µM as parent. This is total drug. With binding unresolved, even the lower pair is uncertain. The higher one exceeds that comparison. We cannot infer what reaches the brain. The change in these different assays cannot tell us which mechanism accounts for it.

Separate nerve-cell images yielded three medicines with usable glutamate neuron observations and two in LUHMES. No paired improvement appeared in either. Nine medicines had a precursor-cell reading whose count control failed. Even including those produced no repeat across levels. No GABA pair was available.

## A common check for trouble in cells

The [mitochondrial study](https://pmc.ncbi.nlm.nih.gov/articles/PMC4286281/) provided 8,370 sample and level combinations on 546 sample IDs for 342 distinct medicines. The same data can appear in all three projects. We measured a fall of 30 points in the dye ratio while ATP fell at most 20 points. We required two tested concentrations at least twofold apart on the same sample. Of the 342, 38 showed this pattern somewhere. Within the original lower free blood estimate we could check 255 medicines twice, and within the upper estimate 268. Neither set had a repeated warning. This one-hour test tells us little about later injury. A dye response can reflect interference. The green dye control missed the preset minimum. Only the red channel had adequate controls. The required ratio and ATP records were available as normalized numbers without the original wells. Demanding all original wells would make this check unavailable.

| Same sample at two levels | COPD | Bone | Memory |
|---|---:|---:|---:|
| Could check | 314 | 186 | 122 |
| Warning anywhere on the grid | 35 | 19 | 13 |
| Plus red-channel change | 33 | 19 | 13 |
| At adjacent levels at least twofold apart | 34 | 18 | 12 |
| At the highest two neighboring levels | 26 | 12 | 10 |
| At every level between the first and last warning | 30 | 16 | 11 |
| Different samples disagreed on a repeated warning | 10 | 4 | 5 |
| Ratio and ATP both fell at two levels | 9 | 5 | 3 |
| Pair within the lower blood estimate | 234 | 147 | 92 |
| Previously missing, with a pair within that estimate | 122 | 44 | 86 |

Each row is a separate check. A drug can contribute to more than one. The last row counts 252 previously incomplete drug–disease comparisons. The additional data can signal a problem, but cannot replace a gene measurement or prove safety.

## Why disulfiram needs a separate note

Disulfiram had three apparent warnings under the previous blood ceiling. They occurred at 0.165, 18.43 and 18.80 µM. **Each involved a different sample ID.** At 0.147–0.150 µM the other two samples did not agree with the first. Pooling them into one series would produce a false repeat. The [longer cell test](TIMES.md) that flagged 0.150 µM under a stricter sample rule used a different sample from the 0.165 µM one-hour flag.

The original compilation gave a total peak of 70 µM and a free estimate of 18.9 µM. That estimate is questionable. In [a review of measured parent drug](https://pmc.ncbi.nlm.nih.gov/articles/PMC10726457/), the first group in Table 1 reached about 0.34 µM total. An older study reported roughly 1.35 µM. There is [substantial variation](https://pubmed.ncbi.nlm.nih.gov/6090051/) and [rapid breakdown](https://pubmed.ncbi.nlm.nih.gov/6318285/). One [binding study](https://pubmed.ncbi.nlm.nih.gov/1982309/) measured 96.1% bound at 0.2–0.8 µM. Using that average at 0.34 µM would give roughly **0.013 µM free**. Even using the earlier 27% free gives 0.092 µM at that peak. These are sensitivity calculations from different sources. Neither supports treating 18.9 µM free as established. We would seek better human measurements before using the old estimate. No proposed level or dose follows from this comparison.

[Back to the local results](README.md) · [Source and calculation details](REPLAY.md)
