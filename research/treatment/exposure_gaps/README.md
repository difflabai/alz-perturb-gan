# Could blood studies close the gaps in our Alzheimer’s search?

**No. All 24 medicines that lacked a blood estimate also needed another lab level.** New blood measurements tell us more about three of them. None has enough evidence to complete the comparison. Of 193 medicines we could check 10. All 10 fell short. We still need data for 183.

| Medicine | What the new information tells us |
|---|---|
| [Adapalene](https://clinicaltrials.gov/study/NCT00660985?tab=results) | Even the total measured after using the gel was far below our one lab reading. |
| [Estriol](https://clinicaltrials.gov/study/NCT01370551?tab=results) | Blood levels with a vaginal combination tablet were also below the only reading. |
| [Trimethobenzamide](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2001/017531_S010_TIGAN_CAPSULE_AP.pdf#page=28) | We need to know what fraction of the drug was free, and we need another lab level. |

Both CellGemma profile rankings put **adapalene** in the first ten. The gel measurements tell us to seek much lower test levels. They cannot tell us how much drug reaches the brain. The next useful question is whether an effect holds at a credible brain exposure and protects function in human nerve cells. The goal is to preserve memory and everyday independence.

[Look up all 193 medicines](https://difflabai.github.io/alz-perturb-gan/#blood-data) · [What changed for each medicine](updates.csv) · [Blood measurements and sources](thresholds.csv) · [Patient studies](../direct_trials/README.md)

## What did we learn?

We found human measurements for **three** of the 24 open blood questions. Two used more drug in the lab than the totals we found. The third still needs another level and a measurement of the free fraction. We still have no usable estimate or upper limit for **21** medicines. [All earlier blood gaps](inventory.csv) · [All current results](current.csv)

None of the six new comparisons across the three projects came from the original top tens. The frozen ParticleGAN 0.18.1 scores agreed with all six gene shortfalls. Both methods used the same drug measurements. We learned which tests can be compared. The results do not tell us which method is better.

## Repeat measurements

**10 of the 10 shortfalls held up** when we required usable samples from at least two plates at each level. All ten used the original levels. Repeated plates cannot tell us how many people would benefit. [Repeat counts](quality.csv) · [How we checked](../quality/REPLAY.md)

## Which level first?

Checking the lower level first would have saved **9 second measurements in 10 comparisons**. All of these fell short, so that saving may overstate what to expect in a new search. For **7** open comparisons the higher reading already missed the gene target. Testing just its lower partner cannot change that pair. [Individual pairs](pairs.csv) · [Missing partners](partial.csv) · [Original model comparisons](../first_result/README.md)

## Shared measurements

For **34 medicines** in this project, we already have growth data at levels where new gene readings could settle a comparison. 10 were in the top ten for at least one ranking. [See the tests in order](stages.csv) · [All levels and growth results](measurements.csv) · [How much uncertainty is left between methods](bounds.csv)

Across all three projects, **65 medicines** give us **99** possible comparisons. Two need one gene reading each. The other 97 need two. A choice of five levels covers all 97, using two per comparison. Choosing from two levels alone covers 93. We still need 196 cell-specific readings before repeats. Only 19 of the 97 had a second original blood reference. Using all the recorded estimates together leaves 96 of 97 with a plan. [Every combination](grid.csv)

![Two levels cover 93 of 97 comparisons. Five cover 97, with 82 reaching at least a quarter of the estimated peak.](coverage.svg)

[What we counted](PLAN.md) · [Sources, exclusions and reproduction](REPLAY.md) · [Earlier comparison](../common_levels/README.md)

These are research questions. Blood measurements in different populations and formulations cannot establish sustained tissue exposure, safety or treatment benefit.
