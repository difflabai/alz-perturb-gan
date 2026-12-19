# Reproduce the neural comparison

Use the [decisions at enrollment](decisions_at_enrollment.csv). This is a byte-for-byte copy of the [original input](https://github.com/difflabai/alz-perturb-gan/blob/5a2ec06f4814a8098f3174e47e0122edcb1e87b5/docs/decisions.csv). Subsequent work changed blood estimates on the website. The study keeps its original inputs and checksums for the data.

We used the archived [Rodriguez et al. dataset](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164788) and [Supplementary Data 3](https://doi.org/10.1038/s41467-021-21330-0). Our question, treatment comparisons and scoring differ from the original paper. The [frozen plan](PLAN.md) and [predictions](predictions.csv) precede reading the GEO count file. The scores use both the measured Alzheimer’s disease contrast and the [separate models trained with ParticleGAN 0.18.1](../repurpose/REPLAY.md). No new fit uses this validation set.

## Quick replay

Run in this folder in the [product search environment](../repurpose/requirements.txt) with Python 3.11. The file called `score.py` here only replays the published drug comparisons. There are no patient-level records.

```sh
unset MKL_CBWR
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
sha256sum -c SHA256SUMS
python -B score.py --check
python -B -m unittest test_neural
```

## Rebuild from the sources

```sh
d=$(mktemp -d)
series=https://ftp.ncbi.nlm.nih.gov/geo/series/GSE164nnn/GSE164788
curl -fLSs "$series/matrix/GSE164788_series_matrix.txt.gz" -o "$d/matrix.gz"
curl -fLSs "$series/suppl/GSE164788_deduplicated_counts.csv.gz" -o "$d/counts.gz"
curl -fLSs https://pmc-oa-opendata.s3.amazonaws.com/PMC7884393.1/41467_2021_21330_MOESM4_ESM.xlsx -o "$d/source4.xlsx"
curl -fLSs https://lincs.hms.harvard.edu/_static/db/prod-20200624/small_molecules.sdf -o "$d/hms.sdf"
python -B enroll.py "$d" --check
python -B matrix.py "$d" --check
python -B score.py --check
```

[Enrollment](enroll.py) and [matrix extraction](matrix.py) check source hashes. The methods retain measured and hypothetical comparisons separately.

- **Identity.** [85 reagent and plate records](reagents.csv) describe 80 study compounds. We verified 77 unique structures from [HMS](https://lincs.hms.harvard.edu/db/sm/index.html). We required exact chemical keys across all salt records. A common name or matching first block is insufficient. Of 14 shared names in our list of 193, 11 matched in full, two lacked stereochemical detail and one lacked the registry entry. [Metformin](https://pubchem.ncbi.nlm.nih.gov/compound/4091) is a label-only sensitivity check, excluded from model comparisons. Additional measurements outside registered plate and label combinations cannot add a drug.
- **Sample counts.** The GEO description refers to 765 samples. The [metadata](plates.csv) contain 764 distinct well IDs. The raw file contains 772 distinct sample labels in long format, represented by 8,879,947 nonzero count rows. Our join includes all 764 exact IDs. Eight unmatched identifiers include alternate versions of P11. We retained the exact ID once where listed. A further 81 samples fell below 30,000 counts. [Total counts and exclusion reasons](coverage.csv) are provided for every well. The remaining 683 include 11 and 12 vehicle wells on the two plates. The study used a single ReNcell VM line differentiated into a mixture of neural cells and glia.
- **Gene scores.** [Archived subset](counts.csv.gz) contains integer counts for all 940 genes with both contrasts. Library sizes include all genes. After log transformation of counts per million plus one, compare treated and control means within a plate. Use the negative Pearson correlation across genes with the disease contrast. The score of the mean need not equal the mean score. In [levels.csv](levels.csv), `direct` uses the measured contrast and `separate` the reconstruction. `smaller_offset` changes the added constant to 0.1. [Individual measurements](wells.csv) include the score recalculated after omitting the indicated well. Blank scores are unknown. No group with fewer than three usable drug wells is scored.
- **Exposure.** [Locked level choices](exposure.csv) and [results](pairs.csv) show that the metformin label at 1 and 3 µM gave −0.0172 and +0.0203. At 3 and 10 µM both were positive. Only the lower 0.3 µM was below the measured spinal fluid mean. Pazopanib at 0.3 and 1 µM gave +0.0092 and +0.0048. Changing the offset or leaving out one well could reverse this. The [binding scenario](https://pubmed.ncbi.nlm.nih.gov/26572909/) uses 132.9 × 0.0106 ÷ 100 = 0.0141 µM. The estimated 1% free in the [original data](../extended/enrolled.csv) could reflect rounding.
- **Control check.** Use the weaker direct score of the two levels. On DGE1 there are 4,620 unordered pairs of disjoint triplets drawn from 11 vehicle wells. Compare each triplet to the other five wells, then take the weaker of their two scores. The fractions at least as large as the observed weaker score were 2,146/4,620 for the first metformin pair, 1,332/4,620 with its alternate blood estimate and 1,218/4,620 for pazopanib. There were no exact ties. These are heavily overlapping comparisons. They are descriptive and cannot be read as independent trials.
- **Ranking.** [Fixed-level measurements](fixed.csv) cover ten listed drugs with original rankings plus four historical drugs outside the lists. Ponatinib lacked an original prediction and missed the well requirement at 10 µM. Bosutinib and sorafenib were ranked but lacked three usable wells at one or both levels. Eight had both readings and a rank. At 10 µM, five of eight directions agreed with the original lab. The [rank correlation](agreement.csv) was 0.60. The four historical drugs were excluded from the eight. [Method results](methods.csv) include the number in the original top ten with both measurements, which ranged from zero to two. The 33 lists gave no positive overlaps at the two fixed levels within those original tens. Choosing five from the common eight is a separate comparison. Omitting one [chemical family](families.csv) at a time gave two to three direction matches for the earlier measurement, one to two for ParticleGAN and zero to one for its repeat. No one can infer a treatment effect from the counts.
