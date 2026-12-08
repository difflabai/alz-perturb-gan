# Which Alzheimer neuron-screen hits warrant a retest with microglia?

**Keep a lower concentration in the retest.** Three compounds missed the synapse-and-dendrite criterion at a measured higher concentration and passed at a lower one. The clearest example was saracatinib. At 12.5 µM, synapse rescue fell from 34% without microglia to −2% with them. With microglia present it reached 65% at both 0.78 and 3.13 µM. A high-concentration failure would have discarded that response. These are structural measurements after a laboratory amyloid challenge. [Four-dose results](dose_series.csv) · [Bassil et al., Tables S2–S3](https://doi.org/10.1038/s41467-021-25344-6)

**ParticleGAN did not qualify to choose five retests.** With all doses of each test compound held out of fitting, its first five choices produced one documented hit, one failure and three unreported outcomes. Directly ranking the simpler culture’s measurements gave two hits and three failures, with all five outcomes available. The model also had greater error on the measured pairs. Unreported outcomes leave open how many of the other choices would succeed in a complete experiment. [Frozen choices](frozen_queues.csv) · [Observed outcomes for each choice](selected.csv)

![Five-slot results for each ranking method at left. At right, the measured joint structural score for four compounds across concentrations in cultures with microglia.](synapse_screen.png)

## What did the forecasts actually recover?

Bassil et al. tested 70 selected compounds. The supplement reports selected concentration–response measurements. At the two common screened concentrations, 12.5 and 50 µM, the source neuron–astrocyte culture had 38 reported pairs from 27 compounds. Twenty compounds shared 27 measured pairs with the microglia-containing culture. All 38 received out-of-fold forecasts. Requiring a nonnegative source neuronal-count response left 32 pairs from 22 compounds for retest selection. Triple cultures lacked that count. Success required ≥30% rescue of both dendritic area and synapse count with nonnegative axon rescue. The continuous score is the minimum of synapse rescue, dendrite rescue and axon rescue plus 30 points. [Protocol](PROTOCOL.md) · [Source library and extraction](../../paper_watch/drug_screen/amyloid_check/README.md)

| Five-slot method | Confirmed | Failed | Unknown | Confirmed when restricted to reported target pairs | Mean absolute score error per compound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct source score | 2 | 3 | 0 | 2 | 32.0 |
| Ridge regression | 2 | 1 | 2 | 4 | 29.5 |
| Three nearest training pairs | 2 | 1 | 2 | 3 | 28.6 |
| Training mean | 2 | 1 | 2 | 2 | 24.5 |
| ParticleGAN | 1 | 1 | 3 | 3 | 37.7 |

Restricting the queue to reported target pairs changes the candidate set using information unavailable when scheduling the assays. For the full queue, uniform sampling of eligible compounds followed by one random eligible dose averaged 1.59 confirmed and 1.70 unknown outcomes in five slots. At ten slots ParticleGAN reached three confirmed hits, three failures and four unknowns. Direct ranking reached five confirmed, three failures and two unknowns. The training mean is constant within each fold. Its pooled ranking also reflects differences between folds and the prespecified lower-dose and alphabetical tie breaks. [All budgets and thresholds](queues_scored.csv) · [Random selection](random.csv) · [Prediction errors](errors.csv)

The model’s one confirmed choice was C 646 at 50 µM (39% synapse, 37% dendrite and 53% axon rescue). The direct score’s two were GNE-3511 and luteolin, both at 50 µM. GNE-3511 passed at all four reported concentrations including 0.78 µM (79% synapse, 91% dendrite and 85% axon rescue). This makes it a useful positive comparator for an independent donor experiment. Its published brain penetration was studied in animals. The experiment supplies no tolerated human brain exposure for GNE-3511. A different DLK inhibitor, GDC-0134, had a grade 4 optic ischemic neuropathy in its ALS safety study, and the investigators did not identify an adequately tolerated dose. Molecular identity and disease both differ. The next discriminating comparison would retain a drug-alone control, blind the independent donor measurements, and test whether the structural effect is accompanied by preserved electrical activity and neuronal viability at the same exposure. [Measured selections](selected.csv) · [GNE-3511 discovery study](https://doi.org/10.1021/jm5013984) · [GDC-0134 trial](https://doi.org/10.1002/acn3.51491)

## What was missed at the higher concentrations?

We froze a secondary lower-dose check after seeing saracatinib’s reversal. Two other compounds also failed a measured high dose and passed a lower one. The joint score for PDI inhibitor 16F16 went from −6 at 12.5 µM and −5 at 50 µM to +43 at 3.13 µM. Ac-Leu-Leu-Nle-CHO went from +18 at 12.5 µM to +38 at 3.13 µM, then fell to +14 at 0.78 µM. Across the 27 source compounds, seven had a documented hit at one or both lower doses, three failed at both, and 17 remain unresolved. In a two-dose retest of each method’s first five compounds, all five of ParticleGAN’s lower-dose outcomes remained unresolved. The direct queue had two documented hits, one failure and two unknowns. This same-lab extension evaluates a concentration choice, and its dose curves still need an independent donor panel. [Frozen secondary question](LOW_DOSE.md) · [Lower-dose queues](low_queues.csv) · [Results by chosen high dose](high_to_low.csv)

## What does saracatinib’s cellular response mean for patients?

An independent laboratory tested **10 nM** saracatinib in neurons from one APOE ε2/ε3 control iPSC line. In its 72-hour recordings, the mean inward sodium current was approximately 426 pA with amyloid challenge alone, 1,434 pA with challenge plus saracatinib and 1,749 pA with scrambled control peptide. The drug-treated cells recovered about 76% of that between-group gap. Burst amplitude recovered about 95% of its control gap, while burst duration overshot the reference. There were nine patched drug-plus-challenge cells for these measures. The assay compared groups of cells and did not follow an individual’s lost function through recovery. Neither electrophysiology nor stained synaptic puncta measure memory. [Independent study, Figure 3C–F](https://doi.org/10.1002/alz.14044) · [All four digitized endpoints and drug-alone controls](electrical.csv)

In the early human pharmacokinetic study, CSF trough concentrations were 2.1–8.3 nM at 100 mg daily and 2.5–14.0 nM at 125 mg. The 10 nM cell exposure falls within the latter observed range. In a separate 52-week randomized trial in mild Alzheimer’s disease, mean CSF concentration in the 13 on-treatment participants sampled was 4.3 nM (SD 2.5). Even the lowest structural-screen concentration of 0.78 µM was about 181 times that mean. Nominal culture concentration and free exposure in brain tissue are not interchangeable. ADAS-Cog11 worsened by 7.26 points on saracatinib and 6.14 on placebo (p=.39). Daily-function scores fell by 9.49 and 7.64 points, respectively (p=.29). Early treatment discontinuation was 21/79 versus 11/80, and gastrointestinal events were reported in 38/79 versus 23/80. These human data support keeping saracatinib as a low-concentration assay comparator. They give no basis for advancing that regimen as a treatment for memory or independence. [Phase 1b exposure](https://doi.org/10.1186/s13195-015-0119-0) · [Randomized trial](https://doi.org/10.1001/jamaneurol.2019.2050) · [Clinical comparisons](clinical.csv)

## Reproduction

The archived predictions preceded scoring. Source and target come from one laboratory’s selected screen. Its tables have no independent biological-donor counts per drug. ParticleGAN runs use the latest verified 0.16.2 wheel and the shared ALZ Unified v17 specification. Sixteen fits cover four whole-compound folds, two settings and two seeds. All eight matched setting pairs had identical arrays. Compound-weighted error increased from 25.9 to 30.3 to 37.7 points at 750, 1,500 and 3,000 updates. The early checkpoint produced two confirmed hits, three failures and no unknowns. One independent refit reproduced all archived arrays for that fit. A second extraction of the original PDF checked all 175 source dose rows. An independent distance calculation reproduced all 38 final primary forecasts. [All predictions](forecasts.csv) · [Weights and generated samples](weights) · [Release specification](../replication_priorities/inputs/formulation.json)

Run from this directory with the [pinned ParticleGAN environment](../replication_priorities/risk_readout/requirements.txt), pandas, SciPy, lxml, OpenCV, Matplotlib and Poppler. Commands verify the committed tables by default. Add `--write` to regenerate them. The figure command takes a destination path.

```sh
OPENBLAS_NUM_THREADS=1 python -B fit.py --jobs 4
python -B forecast.py
python -B score.py
python -B low_dose.py
python -B anchor.py /tmp/synapse-screen
python -B verify.py /tmp/synapse-screen
python -B figure.py /tmp/synapse-screen/synapse_screen.png
```
