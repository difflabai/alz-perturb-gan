# How to check the direct comparisons

[Research decision](README.md) · [Plan](PLAN.md) · [UK trial](UK.md) · [Other studies](TRIALS.md) · [File hashes](SHA256SUMS)

The [main medicine search](../../METHODS.md) required posted registry results. Many older active comparisons would fail that condition. This separate, targeted follow-up on 24 December 2026 checked for randomized comparisons of oral galantamine with oral donepezil, with daily function at 24 weeks or later as the main outcome. We had already seen selected conclusions and the US adherence results before writing the plan. We did not conduct a blinded systematic review. We did not start a new method contest or compute a pooled treatment effect.

## Search and selection

* The [retrieval code](../../direct_sources.py) gives the exact PubMed query. It combines both medicines, synonyms, indexing terms and trial language with no date or language restriction. We examined titles and available abstracts and checked reference tables. Of [221 PubMed hits](screen.csv), 219 had an abstract. We give [individual reasons](selection.tsv) for 39 records, including every one of the 34 with a clinical trial publication type in our list. The remaining 182 comprised 123 syntheses and 59 records where we found no direct trial. The table records references and hashes in place of copyrighted article text.
* We kept 16 reports for detailed identification, including secondary analyses, ambiguous allocation, a design paper and a comment. They are not 16 independent trials. For instance, a [follow-up](https://pubmed.ncbi.nlm.nih.gov/21891871/) used only the galantamine arm. [Attention results](https://pubmed.ncbi.nlm.nih.gov/18317244/) can overlap the original trials. A [cerebrospinal fluid analysis](https://pubmed.ncbi.nlm.nih.gov/20880294/) draws on multiple studies. The two Chinese GAL-CH-100 accounts [probably overlap](TRIALS.md). We kept the earlier abstract outside the 221 and counted the trial once.
* In [7,802 registry records](../VISIBILITY.md) from the search allowing absent results, [seven](registrations.csv) had both ingredient labels under our intervention matching rules. Only [NCT01362686](https://clinicaltrials.gov/study/NCT01362686?tab=results) had posted results. Four tested another intervention or withdrawal. We found a small [sleep crossover](https://clinicaltrials.gov/study/NCT00750529) and a terminated [imaging trial](https://clinicaltrials.gov/study/NCT00369603) with four participants. [Disposition of all seven](register.tsv). This check can miss trials whose metadata omit an ingredient or match a different condition. We also checked public agency reviews for trials and tables missed by the registry.
* The [Retraction Watch snapshot](https://gitlab.com/crossref/retraction-watch-data/-/tree/067a3c4832d22af35b7700c5eea60499e6df102d) contained 74,926 records. [No identifiers matched](notices.csv) against 221 PMIDs and 200 unique DOIs. PubMed has errata and updates in the wider set. No linked PubMed notices appeared for the 16 focus reports, and no Crossref update for the 15 with a DOI. The memantine report lacked one in the index. These checks can miss corrections and do not verify study conduct, data integrity or independence.

## Inputs and calculations

* [Function and cognition](function.tsv) records means in the original direction. Galantamine is `g` and donepezil is `d`. Direction +1 means higher scores are better, −1 means lower scores are better. A blank is unresolved. For two visits we subtract the baseline arm gap from the final arm gap. If both baseline and final scores are averages over different patients, that subtraction can differ from a mean paired change. The [contrasts](contrasts.csv) explicitly say whether each interval refers to a change or only the final levels. `figure_change` marks secondary readings from a graph. No standard errors were inferred for them.
* For independent change means, use the square root of the sum of their squared standard errors. A standard deviation first requires division by the square root of the number with observations. [UK scenarios](bristol.csv) subtract twice the assumed correlation times the product of the two standard errors from the variance of the contrast. For the [Japanese paired scenarios](paired.csv) use that calculation within each arm for baseline and end scores and then combine the arms independently. The paired two-sided cutoff uses 18 degrees of freedom. Normal 95% intervals are supplemented with t intervals using 18 degrees of freedom, the lower limit of Welch degrees of freedom with 19 per group.
* [UK withdrawal reasons](uk_flow.tsv) were read from the scanned sponsor table. [Derived totals](uk_rates.csv), [UK score sensitivity](uk_sensitivity.csv), [Japanese missing-score sensitivity](missing.csv) and [US cost sensitivity](cost.csv) are described with the results. A change in missing outcomes is a scenario. None of these calculations identifies what an unobserved score actually was.
* In [event inputs](events.tsv), `treated` is galantamine. We used counts of people with a named event per stated denominator. Each [risk difference](risks.csv) uses an unadjusted 95% Newcombe interval from the two Wilson intervals. The two-sided Fisher test and Holm adjustment cover all 40 selected rows as a single family. We added this exploratory adjustment after seeing the events. Overlapping categories can be dependent. The nine UK sponsor rows are a reconciliation and include alternative totals for the same people. We did not add them to the family. Only preselected events, reported symptoms and relevant completion measures are present. This review cannot rule out safety problems. Percentages [tested for rounding](proportions.tsv) were kept distinct from the counts, including when a unique event count fit.
* [Published prices](../../ACCESS.md) use the [same four formulations](../../forms.csv) as the parent review. [Product-level calculations](presentations.csv) group English net ingredient cost, quantity and items by presentation code and name within generic equivalent. We check exact sums against [the original totals](../../tables/england.csv) and price fixed quantities before rounding to pennies or cents.

## Replay

From the [available_medicines directory](../../README.md), Python 3.11 or newer can verify all three aggregate manifests, run 12 tests and regenerate ten calculated tables offline. The independent implementation uses NumPy, pandas, SciPy and statsmodels.

```sh
python3 -S -m unittest -q test_direct
python3 -S verify_direct.py
python3 independent_direct.py
```

For a source replay, use a fresh directory outside Git. The downloader uses Requests. The live search reports any changes, while extraction uses the 221 pinned identifiers. The last two commands also check English dispensing. Use the October 2026 `pca.csv` from the [price source manifest](../../markets.csv) or the [parent source replay](../../METHODS.md). To omit dispensing, leave out the `--source` argument and value.

```sh
set -eu
work=$(mktemp -d)
python3 direct_sources.py --download --compare-live --cache "$work" --tables "$work/new"
mkdir -p "$work/sources"
url=$(python3 -c 'import csv; print(next(r["url"] for r in csv.DictReader(open("markets.csv")) if r["file"] == "pca.csv"))')
curl -fsSL "$url" -o "$work/sources/pca.csv"
python3 -S verify_direct.py --cache "$work" --source "$work/sources"
python3 independent_direct.py --source "$work/sources"
```

[Source fingerprints](sources.csv) cover five full-text article bodies with back matter and floats, six PDFs, three figures and one additional indexed abstract. The [verifier](../../verify_direct.py) checks selected machine-readable cells, including the US adherence reasons, and reproduces all 15 CSV files with the sources. Several inputs still require human reading, especially the German scan, trial flow charts, UK [AHRQ evidence table](https://www.ncbi.nlm.nih.gov/books/NBK556560/table/appg.tab3/?report=objectonly), review PDFs and estimates read from graphs. AHRQ figures were transcribed from the public table. A hash cannot verify that transcription. Sources may change, disappear or require access on a later date. The offline replay remains available.

The [second calculation](../../independent_direct.py) uses separate statistical implementations to check 49 risk rows, the 40 adjusted tests, mean contrasts, paired intervals, threshold crossings, 1,170 possible combinations of US cost and assessment outcomes and 17 English presentations. These checks verify arithmetic conditional on inputs. The underlying patient records were unavailable.
