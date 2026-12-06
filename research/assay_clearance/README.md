# Which neuronal injury measurements can a four-dose screen omit?

On a second cortical neuron type, the smaller-adjacent-response rule would have omitted 72 of 81 intermediate measurements for 27 compounds. None of the 81 measurements crossed the 30% neurite-loss threshold, so this test cannot estimate how often the rule overlooks injury. In the original neuronal screen the unadjusted model overlooked three losses, including atorvastatin at 0.03 µM.

At 0.03 µM atorvastatin, ParticleGAN predicted a 13.7% decline in neurite growth. The measured decline was 31.7%, just past the 30% loss threshold. A calibrated rule using the smaller adjacent response retained this measurement and would have skipped 308 of 360 intermediate concentrations without a threshold error in this retrospective screen.

The EPA assay measured neurite growth over 48 hours in developing human cortical neurons derived from one donor. At 0.3 µM the model also missed neurite losses greater than 95% for two organotin compounds. The largest chemical group accounted for 87 of 120 parents. The 14 chemical groups and the single donor constrain both chemical and biological generalization. [Measured concentrations](../dose_window/scored.csv) · [Original neuronal assay and provenance](../../paper_watch/drug_screen/neuronal_tolerance/README.md)

## Test on held-out chemical scaffolds

The seven-dose series included 120 chemical parents from 14 scaffold groups. We supplied the four alternating measured concentrations and withheld the other 360 concentration responses. Starting at the lowest dose, we counted an omitted measurement only if that dose and every preceding dose were above the loss threshold. This catches a single loss followed by recovery. Sufficient evidence to skip a measurement on this grid concerns only the measured assay endpoint. [Frozen decision rule](PROTOCOL.md) · [Every evaluated compound](evaluated.csv)

| Method | Unadjusted skips | Losses skipped | Adjusted skips | Losses skipped after adjustment | Whole scaffolds covered after adjustment |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smaller adjacent response | 338 | 0 | 308 | 0 | 13/14 |
| Log-dose linear interpolation | 345 | 0 | 303 | 0 | 12/14 |
| Shape-preserving cubic | 345 | 0 | 298 | 0 | 12/14 |
| Dose-specific ridge | 345 | 0 | 248 | 0 | 13/14 |
| ALZ v17 primary | 350 | 3 | 0 | 0 | 13/14 |
| ALZ v17 challenger | 350 | 3 | 0 | 0 | 13/14 |

The adjustment uses the largest overprediction for an entire calibration scaffold, across all of its parents and withheld doses. Each scaffold was evaluated once. Its own measurements were excluded from that fold’s calibration. The original models used a separate development set. The one-sided target is 90% coverage of all hidden responses in a new exchangeable scaffold. The folds share calibration observations, the named candidates were deliberately included and the panel was available in an earlier analysis. These counts are retrospective. [Calibration margins](margins.csv) · [Frozen limits and dose indices](prefixes.csv)

The smaller adjacent response covered 13 of 14 scaffolds. Linear interpolation covered 12 of 14 despite zero threshold errors. Different results for bound coverage and threshold errors are possible because a missed bound can still fall on the correct side of the assay floor. Measuring all interior doses would skip zero measurements. Both v17 variants missed the prespecified rule for using the model to omit assays. [All methods, parent and scaffold errors](performance.csv)

## Transfer with the original margins frozen

We recovered all 27 complete seven-dose human GABAergic cortical neuron series with paired cell-count observations from EPA assay endpoints 3166 and 3167. We used neurite length as the target at the same sampled concentrations as the glutamatergic study. Sixteen chemical parents had appeared in the original model or calibration panel. Twenty-five of the 27 belonged to previously seen scaffolds. This comparison mainly tests transfer across neuronal cell types. [EPA data provenance and selected endpoints](../../paper_watch/drug_screen/neuronal_tolerance/README.md) · [Chemical and scaffold overlap by parent](external_inputs.csv)

The smaller adjacent response, adjusted using all 14 original calibration scaffolds, would omit 72 of 81 intermediate assays (72 of 189 concentrations counting the four measured anchors). All seven scaffolds met its simultaneous lower bound. The two parents on previously unseen scaffolds contributed just six intermediate doses, and all six were above the floor. There were **zero observed losses at any intermediate dose in the entire transfer panel**. This leaves sensitivity to injury unidentified. Keep measured loss controls, including the discordant atorvastatin example, when evaluating a new neuronal system. The adjusted primary and adjusted linear interpolation supported zero omissions.

| Adjusted method | Skipped | Observed losses skipped | Whole scaffolds covered |
| --- | ---: | ---: | ---: |
| ALZ v17 primary | 0 | 0 | 7/7 |
| Log-dose linear | 0 | 0 | 7/7 |
| Smaller adjacent response | 72 | 0 | 7/7 |
| Shape-preserving cubic | 1 | 0 | 7/7 |
| Dose-specific ridge | 0 | 0 | 7/7 |

The original four saved models produced the external forecasts using only the four measured anchors. We used all original reserved scaffolds to calibrate and applied the resulting margins without retuning on the new panel. Both v17 variants produced identical forecasts. [Frozen external forecasts](external_forecasts.csv) · [All policies](external_performance.csv) · [Every compound and decision](external_evaluated.csv)

### A functional comparison for the next neuronal screen

Ghatak and colleagues measured electrical activity before and after exposing human cerebral organoids to 10 µM memantine or NitroSynapsin. From Figure 5d, mean firing inhibition was about 43% with memantine and 71% with NitroSynapsin in the PSEN1 M146V line. In the APP Swedish line the corresponding values were 37% and 66%. In wild-type organoids, both inhibited firing by about 36–37%. The drug contrast was therefore roughly 28 percentage points in each familial model and one point in wild type. The different sample counts per bar (5–12) describe recordings or organoids within these lines. They do not supply that many independent people. [Primary organoid measurements](https://pmc.ncbi.nlm.nih.gov/articles/PMC7704704/#F5) · [Digitized bars and sampling units](functional_measurements.csv)

Use matched memantine and vehicle conditions when testing whether a new candidate moves excessive bursting toward the isogenic control range and preserves normal network responses. Record baseline firing and synchrony before treatment, then record both again alongside same-dose viability and neurite growth. A fall in firing alone can also indicate unwanted suppression. The 10 µM organoid exposure has no measured free human brain concentration in this comparison. Replication in cells from people with sporadic disease and evidence on cognition and independence are still needed. The organoid experiment supplies an independent biological benchmark for this decision. Its compounds were outside the held-out dose panel.

## Reproduction

The dose forecasts reuse four archived fits of ParticleGAN 0.16.2 under the ALZ Unified v17 configuration, two variants with two seeds each. The checksum, both transport settings and the learning rates are verified against the ALZ reference. The figure readings are approximate. Their coordinates, scales, figure URLs and original file hashes are recorded. No new neural-network fit was needed. [Four original checkpoints](../dose_window/fits/) · [Exact ALZ formulation](../patient_outcomes/formulation.json) · [Figure coordinates](figure_coordinates.json)

```sh
python -B research/verify_formulation.py --check-pypi
python -B research/dose_window/model.py freeze
python -B research/assay_clearance/prefix.py partition
python -B research/assay_clearance/prefix.py freeze
python -B research/assay_clearance/score.py
python -B research/assay_clearance/test_prefix.py
python -B research/assay_clearance/figures.py --check-sources
python -B research/assay_clearance/external_source.py
python -B research/assay_clearance/transfer.py freeze
python -B research/assay_clearance/transfer.py score
```
