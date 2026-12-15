# What did the missing data change for Alzheimer’s?

We recovered enough data to check **two more medicines**. Decitabine and pazopanib both fell short. For most of the remaining medicines, the missing piece is a lab reading at a lower level.

## Could a missing blood level change the result?

Two medicines had some pair of readings that met both gene and growth requirements. In each case the higher lab level had to reach at least **3.33 µM**.

- **Decitabine** had an estimated free peak of at most 0.645 µM in the [IV study](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=358764ca-4c69-d516-af0c-bf8a348d26ca).
- **Pazopanib** had an upper limit of 1.33 µM from its [mean peak and protein binding](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=115eb5bb-1403-fb3d-e063-6394a90ad320).

**Tretinoin** also had a gene change at two levels, with no matching growth measurements. It needed at least 1.6 µM. Its [oral peak and binding](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=b22d5a07-623a-4645-b87d-a151b86da8d5) give an upper bound below 0.066 µM in the two estimates we reviewed.

We still need data in mature brain cells from different people at plausible brain levels. None of these observations measured memory or independence.

## Where more data would help

In the [original search](../repurpose/PROTOCOL.md), **4 of 172 medicines** had two lab measurements within an estimated peak level of free drug in blood. We asked which missing number could change that decision. We replayed the original rule at every possible peak, without making up any measurements.

| What kept us from completing the original check? | Medicines |
| --- | ---: |
| All tested levels exceeded the original estimate | 113 |
| The only qualifying level missed the gene target | 7 |
| Missing peak and too few lab levels | 38 |
| No possible peak selects a pair meeting the gene target | 6 |
| Every pair meeting the gene target has a growth warning | 1 |
| A suitable peak could leave only growth data missing | 1 |
| A suitable peak could satisfy both checks | 2 |

Those last five rows divide the **48 missing blood estimates**. Only 2 could change the decision by supplying a peak alone. New cell measurements could change which pair the rule chooses for any medicine. A single in-range level that missed cannot be rescued by adding only a lower reading.

## What the second database adds

We matched [e-Drug3D](https://doi.org/10.5281/zenodo.17063565) using the full chemical identity. It supplied **10 missing estimates** of free blood levels. Of these, **2** allowed a two-level comparison. All 2 missed on gene activity. These are existing lab readings paired with another estimate. No new patients or lab observations were added.

We used the second database only when the first lacked a peak. Of 43 medicines with values from both sources, 5 differed by more than tenfold. The typical ratio of the larger estimate to the smaller was 1.9. Formulation, timing, rounding and patient groups can differ. Using the second estimate in place of an existing one would allow 1 additional comparisons that missed. We report those separately. A total blood level alone does not establish free drug exposure.

## Check our work

[Study plan](PROTOCOL.md) · [Decision for every medicine](audit.csv) · [Every possible peak interval](intervals.csv) · [Second reference](reference.csv) · [Human study records and sources](human.csv) · [Study calculations](studies.csv) · [Counts](summary.json)

The rule selects the highest measured level no higher than the peak, then the highest at most half that level. The interval file includes the left endpoint and excludes the right. A blank upper endpoint means no upper limit. Concentrations are in µM. Where binding is given as an inequality we use conservative bounds. Only the separate compiled reference takes its percentages at face value. An interval that includes both passing and failing possibilities stays unresolved.

Run `python3 -B audit.py --check`, `python3 -B studies.py --check` and `python3 -B test_coverage.py` here. These checks need only the standard library. To rebuild the secondary reference, download `e-Drug3D_2118.zip` and `e-Drug3D_2118_PK.csv` from the [pinned record](https://zenodo.org/records/17063565) and run `python reference.py DIRECTORY` with RDKit 2025.9.6. Both input hashes are checked.
