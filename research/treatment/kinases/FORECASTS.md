# Predictions before opening clinical FYN and SRC

12 December 2026. See the [design](PROTOCOL.md), [full rankings](forecasts.csv), [five selections for each method with and without the two prior hypotheses](picks.csv) and [hashes for smaller training sets](subsets.csv).

| Target | First five by the prespecified mixture | Training examples at the cutoff |
| --- | --- | ---: |
| FYN | Dasatinib, TG-100572, bosutinib, ponatinib, foretinib | 0 / 1,151 |
| SRC | Dasatinib, TG-100572, bosutinib, ibrutinib, TAK-901 | 4 / 1,151 |

The structure-only positive-neighbor rule for FYN gives a constant and breaks all ties by the parent key. The regressions can still use the continuum of weaker signals. None can establish activity at 10 nM from the training labels alone. The authors describe the [two-concentration assay](https://pmc.ncbi.nlm.nih.gov/articles/PMC11062922/) as approximate. We use the published matrix and count each of the 22 nonpositive inputs as having no quantitative signal. None is a target label. We align the unique PFE-PKIS3 spelling to PFE-PKIS_3 in the other workbook.

We excluded eight conflicting training identifiers, ten overlaps with the clinical comparison and four test names without a unique PubChem resolution. We use the first alphabetic name for repeated parent connectivity and aggregate responses by median signal. Among 47 clinical names also in the tool paper's clinical identities sheet, 45 keys agree directly. Two further structures agree after tautomer normalization. That normalization also leaves the clinical set distinct from training. The comparison uses the [PubChem parents](pubchem.csv) as retrieved by exact drug name. There are 225 clinical compounds in 207 connected clusters. Some other aliases could remain wrong. Excluding four clinical names may also hide interactions.

The 251 [other inputs](shared.csv) use both reported confidence classes. The two test confidence analyses change the outcomes only. Scores are rounded to eleven decimal places before breaking ties. We use paired cluster resampling with seed 2601212 and tie-aware average precision over all score cutoffs. All methods use the same compounds per comparison. Uniform sampling uses the upper tail of the hypergeometric distribution. Compare the mixture with every structure baseline and each of the two family baselines. The profile-only regression helps isolate what the structures add.
