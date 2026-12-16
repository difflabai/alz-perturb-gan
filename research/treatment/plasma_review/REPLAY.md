# Reproducing the blood study review

The [plan](PLAN.md) precedes this reanalysis. Previous outcomes were known. All comparisons use the same profile cutoffs, chosen dose rule, fixed direct and ParticleGAN scores and quality checks as [before](../missing_levels/REPLAY.md). This is a retrospective audit. A product record establishes ingredient and route. It cannot establish benefit or safety.

## Offline checks

Run in this folder from a complete checkout. Standard library Python 3.11 or later suffices for the core checks. The report builder also uses the existing site dependencies.

```sh
sha256sum -c --quiet SHA256SUMS
python3 -B compare.py
python3 -B evaluate.py
python3 -B replay.py
python3 -B inventory.py
python3 -B test_review.py
python3 -B ../../build.py --check
python3 -B ../../test_charts.py
```

To regenerate after an intentional source change, use `--write` on the four local analysis scripts. After `evaluate.py --write`, regenerate [current.csv](current.csv) with `python3 -B ../../build.py` before replaying. Run the site builder again after the repeat tables change. Start from the committed snapshots. Check every diff before refreshing the manifest.

## Source selection

1. The [priority search](scope.csv) comes from the [earlier blood gaps](../media_limits/limits.csv). We found 70 instances with an existing pair for 48 distinct medicines. The same ingredients occur 15 more times without a pair. The wider catalogue also includes cases without a strictly positive lower estimate and the total-level outliers plus amiloride. We excluded unresolved forms. The two additional free-only outliers were reviewed from the paired sources separately.
2. We searched [ChEMBL 37](https://www.ebi.ac.uk/chembl/) for records with assay type A and the exact parent ID. [Search counts](search.csv) cover every ID including zero matches. [Selected records](activities.csv) preserve original and standardized values for Cmax, fCmax, Fu, Free, logFu and PPB. The three projects share the same archive. ChEMBL data © EMBL-EBI, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Our review flags and selection are derived fields. A search lead alone never establishes a concentration. Some binding records have no relation symbol. We used an explicit measured percentage only after checking the original assay description and species.
3. The [local inventory](inventory.csv) lists all attempted catalogue matches. The search also included targeted full-text and regulatory checks. These were selective. A blank means no verified value added here. [Reviewed exceptions](reviewed.csv) give specific reasons for not using individual reports. Earlier [registry exclusions](../exposure_gaps/reviewed.csv) remain in force.
4. [Database fields](database.csv) retain the row, drug ID, reported units, sources and protein binding. The first source is [Sutherland and colleagues, S Data 2](https://doi.org/10.1038/s41467-023-40064-9). The second is [e-Drug3D 2118](https://doi.org/10.5281/zenodo.17063565). Verify the full parent structure, non-copied value and binding qualifier. The routes listed by a database cannot identify which dose, route, population or formulation produced an isolated number. The values can differ without either being a transcription error. [Agreement](agreement.csv) shows each choice and every intermediate selection using the published profiles and individual wells. Check total and free concentrations separately. The free fraction fold compares free divided by total. Columns 1 and 2 follow database order. An interval may be a sensitivity check across a gap with no reported measurement.
5. [Observations](literature.csv) and [binding](binding.csv) are manually transcribed, with source links, route, context and units. A blank group size means the summary did not give a verified arm count. Multiple arms, crossover periods and repeated visits can cover the same people. They are never added. Retain measured parent summaries matching a listed route. For salts use the measured parent mass. In micromolar units the total equals ng/mL divided by molecular weight in g/mol. For µg/mL multiply that result by 1,000. One mg/L equals one µg/mL and one µg/L equals one ng/mL. The [human binding audit](human.csv) checks full structures separately. Two fractions from different publications may reflect different conditions. Carry the range, including censoring. These bounds are scenarios, never confidence intervals or safe limits.

## Decisions and reversibility

We kept each observed group separate. The [bounds](bounds.csv) report the free fraction needed to reach one test or a pair. Where the fraction is unknown, the range from zero to the reported total is only a ceiling. A pair is never scored as a confirmed miss on that basis. A source may support exclusion above the reported group total without excluding higher levels in other people.

The [complete selection table](windows.csv.gz) includes each study and the continuous envelope, half to double, half to the largest total and each total by itself. Each row runs from an inclusive left boundary to the next measured threshold, exclusive unless marked. Select the highest measured concentration in range and its highest partner at most half as large. We verified every interval with an independent boundary check. The total-only and extended ranges are sensitivity analyses. Entries marked supplement are separate. In the individual-well summary we retained the [original quality review](../individual_wells/README.md). It uses the same lab material. Requiring two plates is a coverage check. Two plates are not two independent biological donors.

* In [results.csv](results.csv), only rows marked `used=1` can change the current lookup. The other rows cover discrepancies, a mixture, serial sampling or preliminary data. [Updated decisions](updates.csv) require a miss across all credible free levels and intervening choices. Pritelivir is based on a secondary human trial summary, [97.3% binding](https://www.accessdata.fda.gov/drugsatfda_docs/label/2026/221154Orig1s000lbl.pdf#page=7) and [measured 2.8% free](https://journals.asm.org/doi/10.1128/aac.02641-14). The original trial details and independent repeats would improve confidence. We excluded the later model-based 4.62 µg/mL. For alitretinoin we used the reported oral peak and conservatively included the censored bound associated with the same full structure. The earlier ambiguous record alone cannot determine a free level.
* Mefloquine is a special case. The [2018 screening catalogue](https://s3.amazonaws.com/data.clue.io/repurposing/downloads/repurposing_samples_20180907.txt) associates BRD-A89585551 with the same non-isomeric record, also marked QC 0. [The clinical product is a racemate](https://www.guidetoimmunopharmacology.org/GRAC/LigandDisplayForward?ligandId=4252&tab=refs). This does not confirm the precise preparation in the lab. The [measured plasma range](https://www.accessdata.fda.gov/drugsatfda_docs/anda/2002/76-175_Mefloquine%20Hydrochloride_Bioeqr.pdf#page=17) would allow a pair for COPD and osteoporosis if the material matched. Both pairs missed. A small reduction in the lower estimate would remove one reading. Do not count either case as resolved.
* [Single readings](single_status.csv), [repeat checks](repeat_status.csv), [pairs](pairs.csv), [model lists](choices.csv) and [bounds on model comparisons](model_bounds.csv) rerun the older methods at these limits. [Gaps](gaps.csv) carries forward every unaffected row, recomputes the cost of new gene tests using the [earlier method](../missing_levels/README.md), and verifies that no new pair meets the same growth reuse criteria. The [previous lookup](../available_peaks/current.csv) remains unchanged.

## Optional archive replay

Install RDKit, openpyxl, pyarrow and requests. Supply the S Data 2 workbook, both e-Drug3D files in one directory, three project root paths, [the human plasma workbook](../media_limits/REPLAY.md), and the [Open Targets 26.09](https://platform.opentargets.org/downloads) drug molecule parquet file. Release 37 API responses can be cached in a separate directory with `fetch.py`. Use the original archive if the live catalogue has advanced. The checked-in extracts are sufficient for all core tests.

```sh
python3 -B sources.py "$S_DATA_2" "$EDRUG" "$LUNG" "$BONE" "$NEURON"
python3 -B archive.py "$PLASMA_SHEET" "$TARGETS/drug_molecule/00000000.parquet"
python3 -B evaluate.py --chemistry
python3 -B fetch.py "$CACHE/chembl37"
```
