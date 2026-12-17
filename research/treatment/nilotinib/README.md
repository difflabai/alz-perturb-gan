# Did nilotinib help people stay independent?

**The study found no clear benefit.** Both groups needed more help after a year. We would keep this drug behind candidates with stronger evidence for preserving function. The study was small enough that it could have missed a benefit or harm.

![Average losses of 5.1 points on nilotinib and 5.4 points on placebo. Eight of 37 people were missing from this table.](../../../docs/nilotinib.svg)

**Why look here?** One of the two final ParticleGAN runs picked nilotinib. The same run using measured cells picked it too. A small [Alzheimer’s trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC7383852/) reported [spinal fluid levels](../human_observations/BRAIN.md) above both proposed lab levels. The registry led us to the study. We went back to the study appendix for scores and to the public RNA files for a comparison with placebo. These are different views of the same trial. We still lack both gene tests at the proposed drug levels.

[See the comparison](https://difflabai.github.io/alz-perturb-gan/#nilotinib) · [Plan written before testing the RNA](PLAN.md) · [All scores](scores.csv) · [Published comparisons](reported.csv) · [Trial registration](https://clinicaltrials.gov/study/NCT02947893)

## How much did people change?

The study assigned 17 people to nilotinib and 20 to placebo. [31 completed treatment](participants.csv). Which scores were reported depended on the test. The treatment group began with a lower daily-function score. We compared changes from each group’s own starting point.

| Test | Nilotinib, start → year 1 | Placebo, start → year 1 | What the change means |
|---|---:|---:|---|
| Everyday activities, ADCS-ADL | 57.8 → 52.7 (12 people) | 63.7 → 58.3 (17) | Lower means less independence |
| Thinking and memory, MMSE | 18.8 → 16.2 (12) | 20.3 → 16.7 (17) | Lower means worse |
| Thinking and memory, ADAS-Cog | 27.9 → 33.9 (13) | 28.7 → 33.2 (17) | Higher means worse |

**Eight missing results could change the story.** The average daily-function score fell 0.3 points less on nilotinib. If the five missing people in that group lost just 1.02 points more on average than those included, the gap disappears. That assumes the three missing on placebo changed like those included on placebo. Or keep the treated average fixed and let the three missing people on placebo lose two points less. These are [what-if calculations](missing.csv). The actual changes are unknown.

The [trial appendix](https://pmc.ncbi.nlm.nih.gov/articles/PMC7383852/#supplementary-materials) reports a 95% interval from −6 to +6 points for the one-year comparison of changes in everyday activities. All eight one-year intervals for change included zero. A faster maze time at six months looked promising in isolation. Its p-value went from 0.03 to 0.23 after accounting for multiple tests. There was no clear difference a year in.

**Harms matter too.** The study reported more agitation and aggression with nilotinib at the higher dose. Five serious events affected three people on placebo. None were recorded on nilotinib. The numbers are too small to settle safety. The trial focused on safety and biological measurements. It cannot establish that the drug works or rule out an effect.

## Could changes in spinal fluid tell the groups apart?

**No reliable separation in our test.** We compared the change in each person with the changes in the other group. A before-and-after difference could occur in both groups. For example, one RNA measurement, miR-3675-3p, rose by 2.60 units on nilotinib and 2.52 on placebo on our log scale. The public spreadsheet marks a change within each arm. The gap between arms was small.

* The [follow-up paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10186647/) reports 17 microRNAs from its analysis of time and treatment. It lists 12 people on nilotinib and 11 on placebo. The [deposited spreadsheet](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE279869) labels 11 on nilotinib and 12 on placebo at each visit. We have no basis to switch the labels. Our analysis uses a different question, test and subset. It cannot verify or overturn the paper’s count.
* For 20 people we could link starting and final samples by the published labels. **13 of 1,050** differences met a 5% threshold in isolation. **None** did after accounting for the number of tests. The most distinct was miR-124-3p, with an adjusted p-value of 0.296.
* We also asked if the whole set of changes could tell which of two people took the drug. A simple model got **72 of 100** comparisons right. The result depended on which samples we could match. Allowing two plausible spelling fixes gave **72 of 121**. Those comparisons reuse 20 or 22 people. Shuffling labels at the person level gave results at least this strong about 12% and 35% of the time, respectively.

**What would help?** A verified key linking visits to the randomized groups would resolve the label question. A reliable clinical advantage on daily function and cognition, with tolerable harms, would change the decision. A better RNA match alone would not.

## Audit and reproduction

[Group counts](coverage.csv) · [Model and permutation results](separation.csv) · [All 1,050 comparisons at each visit and match rule](rna.csv) · [Pinned sources](sources.py)

* The group means and standard deviations come from supplemental Table 8. The missing-score examples use the same people across visits within a row. Counts agree, identity is unknown. Four one-decimal means permit up to ±0.2 points of rounding in the difference. The implied tie for the treated group ranges from 0.34 to 1.70 points of extra loss. This range covers rounding alone.
* The trial’s Tables 9 and 10 compare changes and visit scores respectively. The captions describe medians and the column headings say means. Signs in several comparisons differ from subtraction of the Table 8 averages. We retain the printed signs and intervals without pooling the two estimates. The interval from Table 9 applies to its comparison, not to the 0.3-point descriptive difference. The zero-width maze-error interval gives little information.
* The workbook has 69 columns of measurements from three visits. The second tab lists 1,050 of the 1,085 normalized rows. Every repeated value and visit label in those 46 columns agrees across tabs. We use all 1,050. The two adjusted columns in the workbook compare each arm with its own baseline. The `mentioned` flag records the 15 distinct exact microRNA names found in the body of the paper. It does not identify the complete set of 17.
* There are 67 sample records. Removing the sequencing suffix alone linked 32, too few for the planned two-arm test. Ignoring hyphens linked 65 unambiguously by sample name, treatment and visit. We use the numeric part of the record title to connect visits, treating leading zeros as formatting. For the sensitivity check only, we corrected one transposed prefix and one missing zero. Two columns still lacked matching records. We never pair by column position or similarity of the RNA. These are conditional matches until the trial team can confirm the key.
* We subtract baseline log2(normalized count + 1) from follow-up and compare arm means. We also report medians of changes and the difference using all visit means without requiring pairs. All 13 nominal 12-month differences kept their direction with the full columns. Two had zero median difference. Seven remained below 0.05 without adjustment with the two extra matches. Grouping and normalization came from the public data. The exercise conditions on both.
* We reassign whole change vectors to arms, using exact two-sided tests for individual measurements and Benjamini–Hochberg separately per follow-up and match rule. We score a held-out pair by which assignment gives the smaller sum of squared distances to the remaining arm means. We refit on every split and permutation and count ties as half. For this test we count equal or better scores. See the [plan](PLAN.md) for the random fallback above 250,000 assignments. The source’s normalization precedes splitting. We have no independent trial for validation. No CellGemma or ParticleGAN fit on people was attempted.

Run from this directory with Python 3.11, NumPy 1.26.4 and openpyxl 3.1.5. The first command tests the refits against direct calculations, including unequal group sizes and ties. The next two download and verify five public files. Use a private cache outside the repository. Outputs contain only aggregate results.

```sh
python3 -B verify.py
export OPENBLAS_NUM_THREADS=1
cache=$(mktemp -d)
python3 -B clinical.py "$cache"
python3 -B expression.py "$cache"
git diff --exit-code -- '*.csv'
```
