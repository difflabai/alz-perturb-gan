# EC5026 and learning in mice

**Worth independent replication.** The most interesting observation is the change in escape time over repeated training. The authors reported the last day. We fitted a slope to each mouse. The difference persisted after leaving out any mouse, but the last day carried considerable weight. This exploratory finding does not satisfy the original advancement rule. [Source study](https://www.nature.com/articles/s41593-026-02472-0) · [Our plan before opening the tables](PROTOCOL.md) · [Research note for sharing](share.md)

![Learning over five days and slopes of individual mice](learning.png)

## What we tested first

The published two-sample tests reproduce to rounding. We used one observation per mouse and weighted the sexes equally. We compared all treatment allocations preserving the observed counts by sex, assuming exchangeability among animals with measurements. The source reports 12 animals per arm at assignment. Death and task exclusions can select different groups. The tables cannot link all tasks and survival. [Results and both sexes](animals.csv)

| Original four tests | EC5026 / vehicle | Difference favoring drug, 95% bootstrap interval | Exact two-sided P | Holm P | Worst rank fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Novel object discrimination | 12 / 9 | 0.246 [0.092, 0.398] | 0.0137 | 0.055 | 46/72 |
| Freezing, fraction | 9 / 12 | 0.244 [0.060, 0.428] | 0.0271 | 0.081 | 44/72 |
| Probe target time, percentage points | 10 / 10 | 12.05 [1.52, 22.47] | 0.0610 | 0.122 | 42/72 |
| Faster escape, mean seconds over five days | 10 / 10 | 3.53 [−1.06, 8.08] | 0.1843 | 0.184 | 38/72 |

Every direction survived omission of any mouse and assigning all missing within-sex pairs as losses. These are rank bounds over 72 possible comparisons between the randomized animals. Pairs reuse animals. They cannot count as independent observations or estimate the effect of death. The percentile intervals use 10,000 draws within each observed arm and sex. They are unadjusted and can disagree with the exact tests. **Zero of four** pass the primary corrected threshold. The [decision rule](PROTOCOL.md) specified at least two.

## The timing makes a difference

On training day one, already under treatment, the drug group was 4.95 seconds slower. On day five it was 13.83 seconds faster. With day five replacing the average in the four-test family, day five and object recognition pass (adjusted P 0.021 and 0.041). With both latency measures included, day five alone passes (0.026). [Alternative families](families.csv)

After seeing that difference we [specified two checks](SENSITIVITY.md). The sex-balanced difference in linear improvement was **4.24 seconds per day** [2.75, 5.88]. The difference was 3.39 for females and 5.10 for males. Only six of 64,680 sex-stratified assignments gave a difference at least as extreme in either direction. Dropping one mouse at a time gave 3.55 to 4.72. Treated mice improved faster in 50 of 52 observed same-sex pairs. Improvement from first to last day was 18.79 seconds greater. Conditioning on first-day performance gave a day-five advantage of 14.69 seconds. Treatment predates both measurements. [Trajectory](timing.csv) · [Conditional contrast](conditional.csv)

**Dependence on the final day matters.** An additional check omitting the first day gives 4.24 seconds per day (P 0.0021). Omitting the last gives 3.33 (P 0.068). These analyses reused the data that suggested them. Effects of motivation, motor performance or swimming remain possible. Independent replication should fix the slope and a separate memory readout in advance, account for missing animals and distinguish navigation from swim speed. There is no pretreatment deficit measurement supporting recovery. [Leave each day out](omit_day.csv)

## What is better supported biologically?

* **Tissue.** Recomputed means of two or three replicate readings agree with the reported animal means. Amyloid and Iba1 decrease (adjusted P 0.004 and 0.020). One Iba1 morphology column labels seven vehicle mice male although six started. Two IDs change sex between endpoints. Keeping the printed labels gives 0.087. Using the sex labels shared by the other two measurements gives 0.039. Leave morphology unresolved.
* **Enzyme products.** All 16 comparisons favored lower levels, including four with adjusted P below 0.05, three in plasma and one in cortex. The sheet contains 9 treated and 12 control cortical samples but only 8 and 9 plasma samples per product. The [figure](https://www.nature.com/articles/s41593-026-02472-0/figures/13) describes 9 and 12. A subsequent analysis treating the eight correlated products as one geometric mean per sample gives ratios of 0.61 [0.46, 0.82] in cortex and 0.62 [0.53, 0.72] in plasma. This supports a biochemical effect in mice.
* **Brain exposure.** The nine paired measurements reproduce the fitted slope 0.151, intercept 12.54 ng/g and correlation 0.972. The slope ranges from 0.143 to 0.157 after removing one pair. Forcing the fit through zero gives 0.234. The median individual brain-to-blood ratio is 0.312 mL/g. The separate 48-hour time profiles give ratios of integrated concentrations of 0.725 and 0.663 mL/g. We retained the reported nonzero brain values at time zero. These are different summaries. The plot and methods use blood (ng/mL) and brain (ng/g), while a caption also mentions plasma. [Regression](partition.csv) · [Time profiles](course.csv)
* **Human exposure.** In the [single-dose study in healthy volunteers](https://pmc.ncbi.nlm.nih.gov/articles/PMC11413051/), geometric mean total plasma peaks ranged from 4.69 to 301 ng/mL (about 12 to 742 nM). Mouse blood peaks in the two profiles were 483 and 591 ng/mL. Species, regimens, free fractions and matrices differ. The 0.151 slope cannot convert a human plasma result into a human free brain concentration. In a [trial of GSK2256294 after subarachnoid hemorrhage](https://pubmed.ncbi.nlm.nih.gov/34873674/) a serum change did not translate into a significant CSF ratio change. That is a caution from a different drug and setting. [Conversions](human.csv)

See the [human exposure analysis](WINDOW.md) for a test of whether free EC5026 could plausibly reach the enzyme assay concentrations.

## Reproduce

Save Figure 5 and Extended Data Figure 6 ZIP files linked in the [protocol](PROTOCOL.md) in one folder. Place [the PMC text file](https://pmc-oa-opendata.s3.amazonaws.com/PMC11413051.1/PMC11413051.1.txt) one level above it. The chemical identifier is obtained by `collect.py`. Use the [research environment](../requirements.txt). Files are verified against digests. The chart can be regenerated with Matplotlib 3.10.9 and `--figure --write`. Numerical checks are independent of rendering.

```sh
cd research/treatment/ephx2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B collect.py "$DATA"
python -B mouse.py "$DATA"
python -B trajectory.py "$DATA"
python -B learning.py "$DATA"
python -B -m unittest test_mouse
```

In the results tables the raw arm means precede the multiplier. Within-sex columns and adjusted differences use the sign chosen for an increase in performance or a decrease in tissue or lipid readouts. The study’s spreadsheet is the source of individual data. The plotted calculations and analyses here are our own.
