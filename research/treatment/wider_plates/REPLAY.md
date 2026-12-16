# Check the wider plate comparison

The [rules and the ten choices per method](https://github.com/difflabai/alz-perturb-gan/commit/04300dd5ab15db6b7b2b58542aab23e7dfc75d91) were saved before scoring the individual plates. Previous combined results and some of the control and training data were known. This is a retrospective measurement audit. The 33 rankings use the unchanged [ParticleGAN 0.18.1, ALZ Unified v17 and CellGemma comparison](../repurpose/REPLAY.md).

We corrected a link to the COPD and bone comparison code after the plan was registered. The selection rule is unchanged.

## Verify the tables

Use Python 3.11 and NumPy 1.26.4 in this directory. Scripts check saved output unless passed `--write`. An empty field means unknown or inapplicable. A zero is an observed negative or a count. The tables report archive names to preserve the joins. See [name checks](labels.csv) for cases where an ordinary name could be misleading. Only the full parent identifier is used to link experiments.

```sh
set -e
sha256sum -c --quiet SHA256SUMS
python -B selection.py
python -B pairs.py
python -B ranked.py
python -B totals.py
python -B -m unittest test_wider
```

* [Selection](selection.py) preserves the original ordering for the history subset. The [frozen lists](../../rounds/2026-12-16-wider/picks.json) are scored against [actual observations](../../rounds/2026-12-16-wider/outcomes.csv) at 10 µM on the first and remaining plates. [Individual results](historical.csv) include expanded chemical families. None overlaps a family in the original development set. For each [difference](differences.csv), the lower and upper counts give the ParticleGAN advantage under worst and best outcomes among missing choices. Shared choices cancel. The exact sign comparison swaps the observed contribution of each family as a whole. Holm adjustment covers 64 comparisons. Unobserved results could change any comparison involving missing choices. Ties with no informative families supply no evidence of equivalence.
* [Metadata](metadata.py) keeps the original 24-hour 10 µM ceiling and cell line. [Materials](materials.py) checks the archive against the earlier files. A conflicting passing sample puts that entire level on hold. We set aside 68 levels. The two name checks, structure consistency in the archive and connection to an external compound, answer different questions. A plausible name is insufficient for a link.
* [Plate calculations](aggregate.py) give equal weight to passing detections in an RNA well, to wells on a plate and to plates within each exact level. A plate ID can recur across treatments. The 11768 usable entries in the [plate table](plates.csv.gz) count compound, level and plate combinations. No donor, trial or independent lab was added. Prior combined scores and individual profiles use different scales. [Controls](controls.csv.gz) reproduce the prior solvent data. We verified every [original threshold](../individual_wells/cutoffs.csv) input group including all 165 calibration compounds, even those later held for a material conflict. 0 contributed to the main in-range pairs. We kept the earlier calibration fixed throughout.
* [Level records](levels.csv.gz) keep each original combined measurement and its availability. The labels both, left_only and right_only mean both summaries, individual only and older combined only. Restrict to held = 0 before using individual scores. [Usable levels](summaries.csv.gz) include 6 additional concentrations that had passing samples without an accepted combined profile. Only 1 of those had at least two plates. These exploratory results do not change the original listed search. An absent growth test is never treated as a pass.
* [Growth](growth.csv.gz) is a separate screen in cancer cell lines. We used the closest panel reading within a factor of two, preferring the lower concentration for ties. We required 100 measured lines for a median. A value below 0.8 on the median triggered a warning. A missing required value with no observed warning stayed unknown. A plate, solvent adjustment or growth reading can flag a problem. None establishes safe or effective use in people.

## Interpret the pairs

[Pairs](pairs.py) and [evidence checks](evidence.py) recompute the highest and lower levels at every selection boundary. The high end of each [interval](windows.csv.gz) is excluded. The [earlier comparison](earlier.csv) always shows the original pair, even if an extra concentration now comes between. Its exposure verdict uses the original interval and the [original sources](../other_exposures/sources.csv). The blood table distinguishes the first usable estimate, an alternative estimate and any additional estimate. [Boundaries between estimates](ranges.csv) include intervening changes. None gave two successful direct averages. Estimated free peaks are screening assumptions. Neither the active exposure in tissue nor duration is established.

* **average** requires both plate averages to exceed their fixed gene threshold. Each score uses the mean gene vector before projection. A successful average can therefore exceed either component score.
* **split** uses the first plate in the [original hash order](../individual_wells/tables.py) and the mean of all other plates, at each level. **repeat** requires at least two plates per level, every plate and the average above threshold. A blank indicates too little information. **adjusted** applies the same strict check after subtracting the mean of at least four distinct passing solvent wells on every contributing plate. We could do this for 1 of 1 repeated pairs within the main blood estimates.
* The pg columns repeat the checks using the generated disease reference. This differs from using ParticleGAN to propose ranking weights. Neither test trained new weights. No second disease gene reference was used here.
* [Counts](counts.csv) separate compounds with a prior approval record from the rest. Some contributed to calibration and other model work. Searching many possible peaks is exploratory. Concentrations on the same compound and the same plates reused by different analyses are dependent.

## Replay the raw measurements

Use the three repositories and the pinned inputs from [individual measurements](../individual_wells/REPLAY.md), [chemical records](../available_peaks/README.md) and [growth](../extended/REPLAY.md). Use the named environment variables below. LINCS holds the compound, gene, signature and instance metadata. LEGACY holds the [two pinned earlier files](../available_peaks/history.py). EXT holds growth.csv.gz generated by the extended replay. Use a new empty CACHE, separate from earlier runs. The archive reader supports resuming. This step needs pandas, RDKit, h5py and requests with the versions in those instructions.

```sh
set -e
unset MKL_CBWR
export LUNG BONE NEURON LINCS LEGACY EXT CACHE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$LUNG/research/treatment/wider_plates"
python -B metadata.py "$CACHE" "$LINCS/instinfo_beta.txt" --check
for part in instances controls
do
  python -B ../individual_wells/download.py "$CACHE" --only "$part"
done
python -B aggregate.py "$CACHE" "$EXT/growth.csv.gz" --check
for repo in "$LUNG" "$BONE" "$NEURON"
do
  cd "$repo/research/treatment/wider_plates"
  python -B materials.py "$LINCS/compoundinfo_beta.txt" "$LEGACY" --check
done
```

The input matrices contain 87,344 treatment samples and 9,913 solvent samples across the three projects. We check the IDs, landmark order, array hashes and finite values. Individual replays validate uncompressed contents. The manifest checks exact distributed files.
