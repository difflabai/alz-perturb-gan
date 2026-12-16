# Reproduce the parent drug study review

This [plan](PLAN.md) and its amendment record the scope and the earlier results we already knew. These are retrospective replays of the existing lab data and ParticleGAN reference. No additional training or changes to the gene or growth thresholds. We looked for measurements, without selecting on a particular regulator or assuming that a product listing establishes benefit.

## How a catalogue hit becomes a comparison

1. Read all 13,455 human records in the [NCATS Fast Response Database v1.5](https://drugs.ncats.io/downloads-public). Check the full structure of the measured substance, including stereochemistry. Search names separately for the remaining missing blood peaks. Across three projects, 506 of 593 ingredients matched at least one structure. [Leads](leads.csv) include provisional matches that we reject for a decision. The route comes from listings in the [product table](../extended/products.csv). A match to that route does not verify a particular schedule or formulation.
2. Screen the unresolved drugs with usable material. For this project the [inventory](inventory.csv) includes 20 missing blood estimates. For the separate question about alternative studies, 118 of 153 medicines with a positive lower estimate and recoverable binding information have a [candidate record](candidates.csv). The catalogue values are discovery aids. They include unit errors.
3. Across all three projects, check the 44 records with missing blood estimates that met the source filters, 51 that could bring an existing pair into range using the earlier binding fractions and three others that could clear the gene and growth checks if binding were ignored. [Audit notes](audit.csv) cover these 98 IDs plus five examples outside the filters. Look up the source URL in the corresponding project's leads by NCATS ID. A rejection can record an inability to verify. It does not establish that the article or a useful measurement does not exist.
4. Use [extracted study summaries](literature.csv) and [binding evidence](binding.csv) to check the missing peaks. Of 43 group summaries across the three projects, 35 for eight ingredients qualify. Use the columns marked `new` for decisions. Others give context. We kept only the original drug, separated products, and checked age, sample type, units and group statistic against available evidence. We used the NCATS age classification if the review omitted ages and no contrary evidence was found. That classification can be wrong. Do not infer unbound drug from an unconjugated measurement. Protein binding estimates from a different study are assumptions.
5. Convert ng/mL to µM by dividing by the neutral parent mass in g/mol. Convert pg/mL or ng/L to ng/mL by dividing by 1,000. Multiply by the free fraction. Where binding is unknown, take zero to the total as bounds. Zero and the total are limits, not measured free levels. The [per-group table](bounds.csv) records the minimum free fraction needed for the first measurement and for a pair separated by a factor of two. A fraction above one rules out that comparison for that study.
6. At every possible free level choose the highest gene reading within range and the highest at or below half that reading. The answer can only change at an observed concentration. Evaluate both endpoints and each intervening boundary. Recheck at half the lower estimate, at the total, in individual samples and with repeat plates. See [results](results.csv), [all intervals](windows.csv.gz), [changes](updates.csv), [remaining gaps](gaps.csv), [repeats](repeat_status.csv) and [model comparison limits](model_bounds.csv). The [previous snapshot](../plasma_review/current.csv) stays fixed. A total alone cannot move a drug into the assessed count.
7. Treat studies for drugs with an existing positive estimate as a separate sensitivity analysis. [Alternative sources](alternate_sources.csv) give 113 reported or recomputed group peaks for 13 ingredients across the projects. An anchor identifies a lead, not a claim that the catalogue reported every arm correctly. Use the original units from the source. In particular, [paroxetine](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2001/21-299.pdf_Paroxetine%20Mesylate_BioPharmr.pdf#page=22) used ng/mL and [lofexidine](https://pubmed.ncbi.nlm.nih.gov/18393298/) used ng/L. For [melatonin](https://pmc.ncbi.nlm.nih.gov/articles/PMC4279949/#tbl4) take the simple mean of the five individual peaks per group in Table 4. Preserve the arithmetic or geometric statistic as given for other arms. Repeated observations and study arms can describe the same people. Participant counts apply to the indicated group where available, and are never summed.
8. For each arm, widen the previously recorded binding range to include the other human estimates or limits. Do not infer precision from a single value. In [alternatives](alternatives.csv), `some_pair` requires a pair for at least one admissible free fraction, and `always_pair` requires a pair for every one in that arm. `repeated_pair` requires two plates at each selected level for at least one fraction. The `span_` fields also cover the interval between all included arms and the earlier estimates, including unobserved intermediate values. `previous_binding_` uses the earlier fractions alone. `stress_` spans half the lower limit to the total. `wells_` uses the individual samples, which can cover additional levels. A pair can be measurable and still fail. Never promote the best arm or use the number of arms as a measure of confidence.

## Run the checks

From this directory in a complete checkout, Python 3.11 or later suffices for the offline review. The pinned source files, interpretations and study links allow a reader to challenge a transcription or apply other assumptions independently.

```sh
sha256sum -c --quiet SHA256SUMS
python3 -B screen.py
python3 -B review_peaks.py
python3 -B alternatives.py
python3 -B replay.py
python3 -B -m unittest test_parent
(cd ../../.. && python3 -B research/build.py --check && python3 -B research/test_charts.py)
```

To verify the archive, study structures and parent molecular weights, use RDKit 2025.09.6. The archive checksum and record count are enforced in [catalogue.py](catalogue.py). The original archive remains at NCATS.

```sh
archive=$(mktemp)
curl -fLsS https://drugs.ncats.io/downloads-public/frdb-v2024-12-30.zip -o "$archive"
python3 -B catalogue.py "$archive"
python3 -B review_peaks.py --chemistry
rm -f "$archive"
```
