# Which warnings held up?

**Nine medicines showed a new, sustained warning at two concentrations** within earlier estimates of free drug in blood. The same warning appeared on multiple samples for only two of the nine. Both have important exposure limits. A cell signal alone cannot establish an effect in people.

We joined [five readings over time](https://pmc.ncbi.nlm.nih.gov/articles/PMC5439695/) at the **same concentration on the same sample**. One test measured metabolism. The other detected a signal associated with membrane damage. We looked for a shift of at least 30 points at 32 and 40 hours, absent at 8 and 16 hours. We then required the same test in the same cell line to do it again at a second concentration at least twofold away. Repeated measurements of a sample do not give us new biological donors.

| What we could check | COPD | Bone | Memory | Distinct drugs |
|---|---:|---:|---:|---:|
| Two concentrations at any levels | 282 | 168 | 112 | 310 |
| Previously missing comparisons among them | 180 | 76 | 106 | 237 |
| Two concentrations within the earlier lower blood estimate | 211 | 132 | 86 | 232 |
| Previously missing comparisons in that group | 109 | 40 | 80 | 159 |
| Late warning at both levels even if seen early | 12 | 8 | 2 | 14 |
| New warning at both levels | 7 | 5 | 1 | 9 |
| Of those, still below the cutoff at 24 hours at both levels | 3 | 2 | 0 | 3 |
| Both tests in the same cell line gave a new warning twice | 1 | 0 | 0 | 1 |

A medicine can appear in more than one search. The last column removes that overlap. These are existing cell lines from kidney and liver. They don’t tell us that a medicine improved breathing, bone strength or memory.

## What deserves a closer look?

* **Methotrexate** changed the kidney cell metabolism signal on two samples. The first sustained change appeared at 0.137 µM. Our lower updated blood estimate is about 0.100 µM and the higher proposed COPD test is 0.0025 µM. We did not see the same warning close to those proposed levels. Other concerns from the [previous analysis](../outside_growth/RESULTS.md) remain.
* **Disulfiram** was the only medicine with a warning in both methods on the same cell line at two levels. We saw warnings across three sample IDs starting at about 0.123 µM. Its apparent coverage depends on a [doubtful old blood estimate](../cell_readouts/CHECKS.md). The lower estimate from one human study and a separate binding measurement was roughly 0.013 µM. We would not label these warnings established at usual human exposure.
* **Docetaxel** had a late membrane signal in liver cells on one sample. Three concentrations from 0.01226 to 0.0613 µM were within the lower updated estimate of 0.0878 µM. The proposed COPD gene measurements are far lower. We could not check those levels.
* **Bortezomib, doxorubicin and mitoxantrone** each had one sample with a repeat. Bortezomib changed both liver cell signals at the higher of two concentrations. Only the membrane signal repeated at the lower one. For doxorubicin and mitoxantrone, the metabolic response could reflect slowed growth or another effect on the readout. We do not have a clinical outcome here.
* **Daunorubicin, edaravone and niacin** each had a second sample with at least two levels in range but no corresponding sustained warning at two levels. These samples were not necessarily tested on exactly the same concentration grid. Treat the signals as uncertain.

Requiring an exact chemical identity and a quality pass for the actual sample leaves 76, 46 and 26 medicines with two levels in range. The new warning counts are then two, one and zero. With a stricter 50-point threshold, the counts among the full sets in range are eight, four and one. Raising the threshold can also change an early warning to an early miss, so the later count need not fall.

## Can the time series change a decision?

**It helps us decide which readings need a second look.** Of 32 plans that still fit the [updated exposure review](../active_parent/README.md), six had both levels covered within a factor of 1.25. No late warning appeared near those six pairs. Only nevirapine had a direct sample quality pass for the chosen pair. The others had a related sample check. Cimetidine had an isolated warning near one proposed concentration. With a wider, twofold tolerance we could match 13 pairs. Some nearby alternatives raised a warning, but no single sample raised the same warning at both levels of a proposed pair. A wider tolerance is less conclusive.

We linked 152 drug–disease comparisons to at least two plates of gene measurements within 1.25-fold and the earlier lower blood limit. None was an exact concentration match. Only decitabine in the Alzheimer’s set had two plates over the gene cutoff near such a reading. Just two of nine plates passed at 0.12 µM, the average missed and the original two-level result still fell short.

Outside that blood limit, five drugs had both a late warning and two positive gene readings close in concentration. Only vorinostat in COPD also had a clear growth measurement there. The new warning was at 3.43 µM, above the earlier blood estimate of 0.919 µM. Its liver cell membrane signal rose from 19 points at 24 hours to 73 and 141 at 32 and 40 hours. The scale measures a signal relative to controls. It can exceed 100.

Of 659 earlier [growth forecasts](../outside_growth/REPLAY.md), 583 had a reading within 1.25-fold of the original forecast level and 273 had one exactly there. At levels within the lower blood estimate, 298 and 142 had such readings. Six medicines in the wider comparison and three in the exact comparison had a new warning. An earlier tested level is not necessarily the same as its supporting growth measurement. [All three concentrations](growth_links.csv.gz) are retained.

The [earlier timing check](../cell_readouts/TIMES.md) switched a warning between azacitidine and thioguanine at 9.22 µM. **Neither raised a sustained warning in the new series around that level.** Azacitidine had none anywhere. Thioguanine had one starting at 15.33 µM. This comparison cannot settle the earlier disagreement across other conditions. We see no reason to advance azacitidine for osteoporosis.

[Local results](README.md) · [Compare predictions](MODELS.md) · [Methods and records](REPLAY.md)
