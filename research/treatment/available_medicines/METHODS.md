# How to audit a comparison

[Decisions](README.md) · [Original criteria](PLAN.md) · [Screening](SCOPE.md) · [Reporting discrepancies](INTEGRITY.md) · [Availability](ACCESS.md)

## Two kinds of verification

**From the checked-in aggregates** you can reproduce the denominators, absolute risk calculations, exclusion bounds, arm subtractions, blood-pressure sensitivity analyses, price table and chart. You can check the identifiers, study selection, internal consistency and checksums. This takes under a second here with a standard Python 3.11 installation. From the root of this branch, run

```sh
cd research/treatment/available_medicines
python3 -S verify.py
python3 -S -m unittest -q test_medicines
```

**With the dated source files**, you can also repeat the registry screening and outcome extraction, US package joins, English dispensing totals, label verification, selected table comparisons, bibliographic and notice checks, and checks on the pressure trial workbooks. See [source replay](#source-replay) below. The downloads are public trial summaries, prescribing information, pricing records and scientific sources. No patient records, model outputs or credentials are needed.

A successful replay establishes arithmetic and source agreement within these checks. It cannot recover inaccessible observations, verify that an intervention reached a target in each person or establish that investigators followed a protocol. The analysis is retrospective, selected and unblinded. The earlier [benchmark](../seaad_jepa/README.md) supplied no medical outcomes or drug predictions to this review.

## Follow a single result

1. Start with the [registration map](groups.tsv). For example, `don_sr` compares 23 and 10 mg of donepezil in [NCT00478205](https://clinicaltrials.gov/study/NCT00478205?tab=results). The zero-based pair in each column gives treatment then control for that section. Outcome, safety and flow IDs can differ. A blank can mean the relevant population could not be isolated.
2. For an efficacy row, follow [the outcome map](extract.tsv) to the numbered outcome, stratum and optional analysis in the [ClinicalTrials.gov API](https://clinicaltrials.gov/data-api/api). [Extraction](extract.py) joins the measurement and its denominator by group ID. Counts attached to the category take precedence over the stratum and then the overall outcome count. The code rejects ambiguous categories, incompatible units for a person count and a reported contrast for other groups. Study and results fingerprints are checked before using positional fields.
3. For `left_ae`, the code looks up withdrawals coded **Adverse Event** in the first participant-flow period, with the period's starters as denominators. Here it finds 182/981 and 39/486. In [records.csv](tables/records.csv), `difference_pp` is 100 × (182/981 − 39/486) = **+10.53** percentage points. This is one reason for withdrawal. It need not include every discontinuation associated with an adverse event.
4. For the daily-activity score, look up the change in each arm, the analysis population and the scale before interpretation. Direct subtraction of two values gives an unadjusted contrast in their original units. Each arm changed by −1.2 here. When a statistical model reports a different effect estimate, read that analysis on its own terms.
5. Follow the treatment, formulation, route and strength to [forms.csv](forms.csv), then [US package information](tables/us.csv) or [English dispensing](tables/england.csv). [Label links](tables/labels.csv) refer to an example matching package. A difference on one scale says little about efficacy for another indication.

## Reading the files

| File | Contents and limits |
|---|---|
| [Registry](tables/registry.csv), [additional IDs](tables/additional.csv), [version](tables/version.json) | 1,661 unique randomized registrations with posted results from four overlapping condition queries. Eleven more records were checked separately, including records without posted results. Dates reflect their last registry update. The hashes cover the canonicalized protocol and results sections separately. |
| [Screen](tables/screen.csv), [counts](tables/denominator.csv), [review log](panel.csv) | Names and endpoint-title hits give a search pool. A hit can be a background medicine, an outcome scale mentioning dementia or a study of another population. See [scope](SCOPE.md) for the selected comparisons and later additions. |
| [Records](tables/records.csv) | 253 rows from 46 comparisons in 43 index registrations. Includes 99 reported outcomes, 27 specific adverse-event rows, 66 flow records and 61 serious-event or death totals. Groups, reports and endpoints can overlap. A row is never a vote. |
| [Other counts](supplement.tsv) → [risks](tables/supplement.csv) | 34 arm comparisons read from reports, labels or tables. Source locators refer to the article, corrected publisher text, abstract, label or numbered table. Different accounts of a trial stay separate. The three-year Chapuy counts use denominators from the original [trial](https://pubmed.ncbi.nlm.nih.gov/1331788/). |
| [Rates](rates.tsv) → [differences](tables/rates.csv) | 15 additional comparisons in events per person-year. Subtract displayed rates for the absolute gap. The reported ratios and intervals may come from adjusted models and can differ from the quotient of two displayed rates. |
| [Selected numeric cells](cells.tsv) → [checks](tables/cell_checks.csv) | 40 comparisons in 14 indexed manuscripts, using zero-based row and cell positions within an identified table. Results record exact agreement, agreement at printed precision or compatibility given unknown overlap of serious and other events. A numeric digest covers the values parsed for that check. |
| [Citations](sources.tsv) → [identifiers](tables/papers.csv), [notices](tables/notices.csv) | 59 reports independently indexed by PubMed and DOI. The text digest covers the indexed title and abstract. Notice checks apply to those identifiers. References for timing, regulatory warnings, guidance and product status are linked directly in the reviews. |
| [Source checks](INTEGRITY.md) | [Exclusions](tables/missing.csv), [FDA denominators](tables/freedom.csv) and [dupilumab](tables/dupilumab.csv). The checks expose conflicting source values without replacing them with inferred values. |
| [Pressure analysis](PRESSURE.md) | [Transcription](crhcp.tsv), [one-way standardizations](tables/crhcp_adjustment.csv) and [survival scenarios](tables/crhcp_missing.csv) for a cluster-randomized study. These have different units and assumptions from the two-arm calculations. |
| [Market sources](markets.csv) | Dated file hashes and official links. [Availability](ACCESS.md) describes the price unit, date, jurisdiction and selection. No patient costs are estimated. |

## What the uncertainty means

* **People with an event.** [counts.py](counts.py) uses a two-sided 95% Wilson interval for each independent binomial proportion. For treatment risk p with limits Lp and Up and control risk q with limits Lq and Uq, set d = p − q. The lower bound is d − √((p − Lp)² + (Uq − q)²). The upper bound is d + √((Up − p)² + (q − Lq)²). Multiply by 100. This is the [Newcombe hybrid score method](https://pubmed.ncbi.nlm.nih.gov/9595617/) without continuity correction. Two arms with zero recorded events still have uncertainty. [A second implementation](independent.py) checks all 217 intervals against Statsmodels.
* **Trial analyses.** Percentages, recurrent events, survival estimates, scores, biomarker changes and days are kept in their own units. We do not convert them into numbers of people. `reported_value` and interval columns retain the direction, adjustment and model chosen by the study. Event timing, censoring, competing risks, clustering, stratification, shared controls, site effects and imputation can matter. Prefer the appropriate prespecified trial analysis. The crude intervals offer a check on magnitude. They have no familywise correction and many outcomes were inspected.
* **Harms.** A safety table may have different denominators from flow or efficacy. For a named event use the number of people affected. `other` denotes nonserious events in that section and often has a reporting threshold. Only use a total death count when the registry supplied the corresponding numbers for both groups. A group with incomplete first-period follow-up can include deaths, withdrawals, planned stops and other reasons. This field does not measure loss to follow-up in isolation.
* **Exclusions.** For known group sizes N and M, observed results x/n and y/m, the extreme lower difference is x/N − (y + M − m)/M. The upper difference is (x + N − n)/N − y/M. These are logical limits on the raw difference after including the missing people. They neither account for errors within the observed set nor repair censoring or imputation. [FREEDOM](freedom.py) records the minimum extra treatment cases required to erase a point difference with zero additional control cases, using integer arithmetic.

## Source replay

This is optional. The original run used Python 3.11, Requests 2.34.2, ijson 3.2.0.post0 and openpyxl 3.1.5. The parallel calculations used NumPy 1.26.4, pandas 1.5.3 and Statsmodels 0.15.0. Only the source and independent checks use third-party packages.

Choose a workspace outside Git with at least 1 GB free. Keep the source files there. Current clinical, market and publisher feeds can change in place. A changed response requires review. Running the same query on a later date may yield different studies. In particular, the FDA bulk URLs supply rolling releases. A later file may need to be replaced with a saved copy of the dated release to reproduce the joins. Current responses alone cannot guarantee a historical replay. Public source files are linked under their providers’ terms.

Run these commands from this directory. `registry.py panel` can replace `retrieve` when only the 43 index records are needed for `extract.py`. For all-source verification keep `retrieve`. A full download uses up to 1,672 individual study requests. The checked-in files contain aggregate extracts and references.

```sh
set -eu
work="$(mktemp -d)"
mkdir -p "$work/tables" "$work/fda"
cp tables/registry.csv tables/additional.csv "$work/tables/"
python3 -m venv "$work/env"
py="$work/env/bin/python"
"$py" -m pip install requests ijson openpyxl numpy pandas statsmodels

"$py" registry.py retrieve --cache "$work/trials"
"$py" registry.py verify --cache "$work/trials"
"$py" screen.py --cache "$work/trials" --tables "$work/tables"
"$py" extract.py --cache "$work/trials" --tables "$work/tables"

"$py" market.py --source "$work/sources" --tables "$work/tables" --download
"$py" labels.py --cache "$work/labels" --tables "$work/tables"
"$py" papers.py --cache "$work/papers" --tables "$work/tables" --download
"$py" documents.py --cache "$work/papers" --tables "$work/tables"
"$py" notices.py --cache "$work/papers" --tables "$work/tables" --download
"$py" pressure.py --cache "$work/china" --tables "$work/tables" --download
curl -fsSL https://www.accessdata.fda.gov/drugsatfda_docs/nda/2010/125320s000statr.pdf \
    -o "$work/fda/prolia_stats.pdf"

"$py" verify.py --cache "$work"
"$py" independent.py --source "$work/sources"
```

To audit the original query procedure on a **new** date, use a separate directory. Run `registry.py search` and `screen.py` with both `--cache` and `--tables` set to fresh paths. [registry.py](registry.py) checks pagination totals, repeated IDs within a query, trial design, the snapshot timestamp and overlap. Additional registrations can be fetched separately with `registry.py additional --ids NCT00000542` and the same fresh paths. Update arm indices and review changes before any fresh extraction.

When local files exist, `verify.py --cache` runs without downloading anything. It verifies protocol and results hashes, repeats the screening and extractions, rechecks all market files, article identifiers, selected article cells, notice counts, pressure files and the FDA PDF digest. It writes temporary outputs and compares every calculated field with the checked-in version. Only small floating-point variation in limits and the log-scale midpoint is allowed. `independent.py` redoes the price aggregations and interval calculations separately.

[SHA256SUMS](SHA256SUMS) covers the aggregate inputs and tables. It detects differences from this snapshot. The branch history identifies the plan, later exploratory selections and revisions. Manual interpretation, source choice and text in the reviews remain open to scrutiny.
